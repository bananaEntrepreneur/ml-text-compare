from __future__ import annotations

from types import SimpleNamespace
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nltk.stem import SnowballStemmer
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline


class TextTokenizer:
    """Токенизация английского текста, удаление стоп-слов и опциональный стемминг."""
    def __init__(self, stemming=False):
        self.stemming = stemming
        self.stemmer = SnowballStemmer("english") if stemming else None

    def __call__(self, text):
        tokens = re.findall(r"(?u)\b[a-z]{2,}\b", text.lower())
        tokens = [token for token in tokens if token not in ENGLISH_STOP_WORDS]
        return [self.stemmer.stem(token) for token in tokens] if self.stemmer else tokens


def make_search(model, model_grid, args):
    common = dict(tokenizer=TextTokenizer(), token_pattern=None, lowercase=False,
                  max_features=args.max_features, min_df=args.min_df)
    pipeline = Pipeline([("vectorizer", CountVectorizer(**common)), ("classifier", model)])
    # Separate dictionaries prevent unsupported classifier parameters leaking into other models.
    grid = {"vectorizer": [CountVectorizer(**common), TfidfVectorizer(**common)],
            "vectorizer__tokenizer": [TextTokenizer(False), TextTokenizer(True)],
            "vectorizer__ngram_range": [(1, n) for n in args.ngram_max], **model_grid}
    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=args.seed)
    return GridSearchCV(pipeline, grid, scoring="f1_macro", cv=cv, n_jobs=args.jobs,
                        refit=True, return_train_score=False, error_score="raise", verbose=2)


def describe_params(params):
    return {k.replace("classifier__", "").replace("vectorizer__", ""): (
        type(v).__name__ if k == "vectorizer" else
        ("стемминг" if v.stemming else "без стемминга") if k == "vectorizer__tokenizer" else v
    ) for k, v in params.items()}


def important_words(pipeline, names, n=10):
    vectorizer = pipeline.named_steps["vectorizer"]
    model = pipeline.named_steps["classifier"]
    terms = vectorizer.get_feature_names_out()
    lines = []
    if hasattr(model, "feature_importances_"):
        indices = np.argsort(model.feature_importances_)[-n:][::-1]
        return ["Общая важность признаков случайного леса (не по отдельным классам): " +
                ", ".join(f"{terms[i]} ({model.feature_importances_[i]:.4f})" for i in indices)]
    if isinstance(model, MultinomialNB):
        # Contrast each class with the mean of the other classes to downweight common terms.
        weights = model.feature_log_prob_
        weights = weights - (weights.sum(axis=0) - weights) / (len(weights) - 1)
    else:
        weights = model.coef_
        if weights.shape[0] == 1:  # binary linear models have one signed coefficient vector
            weights = np.vstack([-weights[0], weights[0]])
    for row, cls in zip(weights, model.classes_):
        indices = np.argsort(row)[-n:][::-1]
        lines.append(f"{names[cls]}: " + ", ".join(terms[i] for i in indices))
    return lines


def run(args):
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"),
                              data_home=args.data_home)
    indices = np.arange(len(data.data))
    if args.sample_size is not None and args.sample_size < len(indices):
        indices, _ = train_test_split(indices, train_size=args.sample_size, stratify=data.target,
                                      random_state=args.seed)
    train, test = train_test_split(indices, test_size=args.test_size, stratify=data.target[indices],
                                   random_state=args.seed)
    texts = np.asarray(data.data, dtype=object)
    y = data.target
    models = {
        "MultinomialNB": (MultinomialNB(), {"classifier__alpha": [0.1, 1.0]}),
        "LogisticRegression": (LogisticRegression(max_iter=1000, random_state=args.seed), {"classifier__alpha": [10.0, 1.0]}),
        "LinearSVC": (LinearSVC(max_iter=5000, random_state=args.seed), {"classifier__C": [0.1, 1.0]}),
        "RandomForest": (RandomForestClassifier(n_estimators=args.trees, random_state=args.seed, n_jobs=1),
                         {"classifier__max_features": ["sqrt", "log2"]}),
    }
    rows, cv_rows, report = [], [], []
    for name, (model, grid) in models.items():
        print(f"Обучение: {name}", flush=True)
        search = make_search(model, grid, args)
        search.fit(texts[train], y[train])
        pred = search.predict(texts[test])
        precision, recall, f1, _ = precision_recall_fscore_support(y[test], pred, average="macro", zero_division=0)
        params = describe_params(search.best_params_)
        rows.append({"model": name, "accuracy": accuracy_score(y[test], pred), "precision_macro": precision,
                     "recall_macro": recall, "f1_macro": f1, "cv_f1_macro": search.best_score_,
                     "best_params": json.dumps(params, ensure_ascii=False)})
        for p, score, std in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"], search.cv_results_["std_test_score"]):
            cv_rows.append({"model": name, **describe_params(p), "cv_f1_macro": score, "cv_std": std})
        fig, ax = plt.subplots(figsize=(13, 11))
        ConfusionMatrixDisplay.from_predictions(y[test], pred, labels=np.arange(len(data.target_names)),
            display_labels=data.target_names, xticks_rotation=90, cmap="Blues", values_format="d", ax=ax, colorbar=False)
        ax.set_title(name)
        fig.tight_layout()
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"confusion_{name}.png", dpi=140)
        plt.close(fig)
        report += [f"## {name}", "Лучшие параметры: " + json.dumps(params, ensure_ascii=False),
                   "### Значимые признаки", *important_words(search.best_estimator_, data.target_names),
                   "### Примеры ошибок"]
        errors = np.flatnonzero(pred != y[test])[:args.examples]
        if not len(errors):
            report.append("Ошибок нет.")
        for i in errors:
            snippet = re.sub(r"\s+", " ", texts[test[i]]).strip()[:500] or "[пустой текст после удаления заголовков и цитат]"
            word_count = len(TextTokenizer()(texts[test[i]]))
            report.append(f"- Токенов после очистки: {word_count}; индекс документа: {test[i]}; истинный класс: {data.target_names[y[test[i]]]}; "
                          f"предсказан: {data.target_names[pred[i]]}\n  Текст: {snippet}")
        report.append("")
    results = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    cv_results = pd.DataFrame(cv_rows)
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "results.csv", index=False)
    cv_results.to_csv(out / "cv_results.csv", index=False)
    report += ["## Сравнение настроек на кросс-валидации"]
    for dimension in ("vectorizer", "tokenizer", "ngram_range"):
        grouped = cv_results.groupby(["model", dimension], sort=True)["cv_f1_macro"].mean()
        report.append(f"Средняя macro-F1 по всем остальным настройкам — {dimension}:\n" +
                      "\n".join(f"- {model}, {value}: {score:.4f}" for (model, value), score in grouped.items()))
    report += ["## Интерпретация", "Оценки на тесте относятся только к лучшей по кросс-валидации конфигурации каждой модели. "
               "Для изучения влияния представления и параметров используйте cv_results.csv: сравнивайте строки с одинаковыми остальными настройками. "
               "Примеры ошибок следует читать с учетом пересечения тематик, коротких и неоднозначных текстов и удаления заголовков и цитат; "
               "конкретную причину каждой ошибки нельзя установить только по предсказанию.",
               f"Данные: {len(train)} обучающих и {len(test)} тестовых документов; seed={args.seed}; CV={args.cv}."]
    (out / "analysis.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    print(results.to_string(index=False), flush=True)
    print(f"Результаты сохранены: {out.resolve()}")


def main():
    print("Сравнение моделей классификации текстов")
    print("Нажмите Enter, чтобы использовать значение по умолчанию.")

    try:
        sample_size = int(input("Количество документов (0 — все) [0]: ") or 0)
        max_features = int(input("Максимум признаков [20000]: ") or 20000)
        min_df = int(input("Минимум документов для признака [2]: ") or 2)
        ngram_max = int(input("Максимальная длина n-граммы (1 или 2) [2]: ") or 2)
        if sample_size < 0 or max_features < 1 or min_df < 1 or ngram_max not in (1, 2):
            raise ValueError
    except ValueError:
        print("Ошибка: введите целые положительные значения; размер выборки может быть равен 0.")
        return
    except (EOFError, KeyboardInterrupt):
        print("\nВвод прерван.")
        return

    args = SimpleNamespace(
        output="results", data_home="data", sample_size=sample_size or None,
        max_features=max_features, min_df=min_df,
        ngram_max=list(range(1, ngram_max + 1)), cv=3, jobs=1, trees=50,
        test_size=0.2, seed=42, examples=5,
    )
    run(args)


if __name__ == "__main__":
    main()

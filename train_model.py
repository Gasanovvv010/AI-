"""
Обучение модели прогноза стоимости квартиры (Азербайджан, акцент на Баку).

Запуск:  python train_model.py
Результат:
  - ../backend-fastapi/model.pkl       обученный Pipeline (препроцессинг + модель)
  - ../backend-fastapi/locations.json  города и районы для выпадающих списков
  - apartments.csv                     сгенерированный датасет
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RNG = np.random.default_rng(42)
OUT_DIR = Path(__file__).resolve().parent.parent / "backend-fastapi"

# Средняя цена за 1 м² (AZN) по городам / районам. Данные учебные, приближённые.
LOCATIONS = {
    "Baku": {
        "Sabail": 2400, "Nasimi": 1800, "Narimanov": 1750, "Yasamal": 1650,
        "Khatai": 1600, "Khazar": 1400, "Nizami": 1350, "Binagadi": 1250,
        "Sabunchu": 1000, "Surakhani": 950,
    },
    "Sumgait": {"Center": 1000},
    "Ganja": {"Center": 900},
    "Shirvan": {"Center": 750},
    "Lankaran": {"Center": 700},
}
ANY = "Any"  # район не указан


def generate_dataset(n: int = 6000) -> pd.DataFrame:
    rows = []
    cities = list(LOCATIONS)
    # Баку встречается чаще остальных
    weights = np.array([0.6, 0.15, 0.1, 0.08, 0.07])
    for _ in range(n):
        city = RNG.choice(cities, p=weights)
        districts = LOCATIONS[city]
        district = RNG.choice(list(districts))
        base = districts[district]

        sqm = float(np.clip(RNG.normal(80, 30), 25, 250))
        # число комнат зависит от площади
        bedrooms = int(np.clip(round(sqm / 32 + RNG.normal(0, 0.6)), 1, 6))
        bathrooms = int(np.clip(round(bedrooms / 2 + RNG.normal(0, 0.5)), 1, 4))

        price = sqm * base
        price *= 1 + 0.03 * (bedrooms - 2) + 0.05 * (bathrooms - 1)
        price *= RNG.normal(1, 0.06)  # рыночный шум

        # В части объявлений район не указан -> усредняем по городу
        if RNG.random() < 0.2:
            district = ANY
            base_avg = float(np.mean(list(districts.values())))
            price = sqm * base_avg
            price *= 1 + 0.03 * (bedrooms - 2) + 0.05 * (bathrooms - 1)
            price *= RNG.normal(1, 0.08)

        rows.append(
            {
                "city": city,
                "district": district,
                "square_meters": round(sqm, 1),
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "price_azn": round(price, -2),
            }
        )
    return pd.DataFrame(rows)


def build_pipeline(model) -> Pipeline:
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), ["city", "district"])],
        remainder="passthrough",  # числовые признаки идут как есть
    )
    return Pipeline([("pre", pre), ("model", model)])


def main() -> None:
    df = generate_dataset()
    df.to_csv(Path(__file__).parent / "apartments.csv", index=False)

    X = df[["city", "district", "square_meters", "bedrooms", "bathrooms"]]
    y = df["price_azn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }

    best_name, best_pipe, best_r2 = None, None, -np.inf
    for name, model in candidates.items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        r2, mae = r2_score(y_test, pred), mean_absolute_error(y_test, pred)
        print(f"{name:18s} R2={r2:.4f}  MAE={mae:,.0f} AZN")
        if r2 > best_r2:
            best_name, best_pipe, best_r2 = name, pipe, r2

    print(f"\nЛучшая модель: {best_name} (R2={best_r2:.4f})")

    # Финальное дообучение на всех данных
    best_pipe.fit(X, y)
    OUT_DIR.mkdir(exist_ok=True)
    joblib.dump(best_pipe, OUT_DIR / "model.pkl")

    # Районы показываем только там, где их больше одного (сейчас это Баку)
    locations = {city: (list(d) if len(d) > 1 else []) for city, d in LOCATIONS.items()}
    (OUT_DIR / "locations.json").write_text(
        json.dumps(locations, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Сохранено: {OUT_DIR / 'model.pkl'}")

    sample = pd.DataFrame(
        [{"city": "Baku", "district": ANY, "square_meters": 95, "bedrooms": 3, "bathrooms": 2}]
    )
    print(f"Пример (Baku, 95 м², 3 спальни, 2 ванные): {best_pipe.predict(sample)[0]:,.0f} AZN")


if __name__ == "__main__":
    main()

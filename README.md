# Price Predictor — прогноз стоимости квартиры (AZN)

Цепочка: **React → ASP.NET Core API → FastAPI → ML-модель**

```
frontend/           React (Vite)           http://localhost:5173
backend-aspnet/     ASP.NET Core 8 API     http://localhost:5000
backend-fastapi/    FastAPI + model.pkl    http://localhost:8000
ml/                 обучение модели
```

## Что добавлено сверх базового задания
- Необязательное поле **District** (районы Баку: Sabail, Nasimi, Yasamal и т. д.) — сильно влияет на цену.
- Города: Baku, Sumgait, Ganja, Shirvan, Lankaran (список приходит из API).
- Валидация на всех слоях, понятные сообщения об ошибках, состояние загрузки.
- Модель выбирается автоматически из LinearRegression / RandomForest / GradientBoosting по R².

## Запуск (4 терминала)

### 1. Модель (model.pkl уже лежит в backend-fastapi; этот шаг — чтобы переобучить)
```bash
cd ml
pip install -r requirements.txt
python train_model.py
```

### 2. FastAPI
```bash
cd backend-fastapi
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
# документация: http://localhost:8000/docs
```

### 3. ASP.NET Core API (нужен .NET 8 SDK)
```bash
cd backend-aspnet
dotnet run
```

### 4. React
```bash
cd frontend
npm install
npm run dev
```
Откройте http://localhost:5173, нажмите **Predict**.

## Проверка без интерфейса
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"city":"Baku","district":null,"square_meters":95,"bedrooms":3,"bathrooms":2}'
# {"price":149300,"currency":"AZN"}
```

## Важно
Датасет синтетический (цены за м² по районам заданы приблизительно), поэтому
прогноз учебный, а не рыночная оценка. Для реальных цен замените генерацию на
`apartments.csv` с настоящими объявлениями — остальной код менять не нужно.

Если ваш .NET не 8-й — поменяйте `TargetFramework` в `ApartmentApi.csproj`.
Если порты заняты — поправьте `Urls`/`FastApi:BaseUrl` в `appsettings.json`
и `VITE_API_URL` во фронтенде.

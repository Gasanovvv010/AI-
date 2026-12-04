using System.ComponentModel.DataAnnotations;
using System.Text.Json;
using ApartmentApi.Models;

var builder = WebApplication.CreateBuilder(args);

var fastApiUrl = builder.Configuration["FastApi:BaseUrl"] ?? "http://localhost:8000";
var origins = builder.Configuration.GetSection("Cors:AllowedOrigins").Get<string[]>()
              ?? new[] { "http://localhost:5173" };

// HttpClient для обращения к FastAPI
builder.Services.AddHttpClient("fastapi", c =>
{
    c.BaseAddress = new Uri(fastApiUrl);
    c.Timeout = TimeSpan.FromSeconds(15);
});

// CORS: разрешаем React-приложению (Vite) обращаться к API
builder.Services.AddCors(o => o.AddDefaultPolicy(p =>
    p.WithOrigins(origins).AllowAnyHeader().AllowAnyMethod()));

var app = builder.Build();
app.UseCors();

app.MapGet("/api/health", () => Results.Ok(new { status = "ok" }));

// Списки городов/районов (проксируем из FastAPI)
app.MapGet("/api/options", async (IHttpClientFactory factory) =>
{
    try
    {
        var client = factory.CreateClient("fastapi");
        var json = await client.GetStringAsync("/options");
        return Results.Content(json, "application/json");
    }
    catch (HttpRequestException)
    {
        return Results.Problem("ML-сервис (FastAPI) недоступен.", statusCode: 502);
    }
});

// Прогноз цены: React -> ASP.NET -> FastAPI -> модель
app.MapPost("/api/predict", async (PredictRequest request, IHttpClientFactory factory) =>
{
    var errors = new List<ValidationResult>();
    if (!Validator.TryValidateObject(request, new ValidationContext(request), errors, true))
    {
        return Results.BadRequest(new { error = string.Join("; ", errors.Select(e => e.ErrorMessage)) });
    }

    try
    {
        var client = factory.CreateClient("fastapi");
        var response = await client.PostAsJsonAsync("/predict", request);

        if (!response.IsSuccessStatusCode)
        {
            var body = await response.Content.ReadAsStringAsync();
            return Results.Json(new { error = $"Ошибка ML-сервиса: {body}" },
                statusCode: (int)response.StatusCode);
        }

        var result = await response.Content.ReadFromJsonAsync<PredictResponse>();
        return Results.Ok(result);
    }
    catch (HttpRequestException)
    {
        return Results.Json(new { error = "ML-сервис (FastAPI) недоступен. Запущен ли uvicorn на порту 8000?" },
            statusCode: 502);
    }
    catch (TaskCanceledException)
    {
        return Results.Json(new { error = "ML-сервис не ответил вовремя." }, statusCode: 504);
    }
});

app.Run();

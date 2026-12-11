# Portfolio Optimization API

REST API desarrollada en Python con **FastAPI** para estimar portafolios óptimos a partir de retornos diarios en formato CSV.

---

## 1. Arquitectura y Flujo Lógico

```mermaid
flowchart LR
    Client["Cliente HTTP / cURL"] -->|HTTPS :443| Funnel["Tailscale Funnel"]
    Funnel -->|HTTP 127.0.0.1:8000| Uvicorn["Uvicorn ASGI Server"]
    Uvicorn --> FastAPI["FastAPI (app/main.py)"]
    FastAPI -->|Validación| Schemas["Pydantic (app/schemas.py)"]
    FastAPI -->|Matriz de retornos| Optimizer["Markowitz + Ledoit-Wolf (app/optimizer.py)"]
    Optimizer -->|Pesos óptimos JSON| FastAPI
```

### Cómo funciona paso a paso
1. **Recepción y validación (`app/main.py`):**
   - `POST /optimize-portfolio` recibe `multipart/form-data` con `file` (CSV), `risk_level` (`float > 0`) y `max_weight` (`0 < float <= 1`).
   - Se valida que el CSV no esté vacío, tenga al menos 2 activos numéricos, al menos 2 filas válidas (descartando `NaN` y columnas no numéricas como fechas) y que $N \cdot \text{max\_weight} \ge 1.0$.
2. **Estimación de parámetros (`app/optimizer.py`):**
   - Retornos esperados anualizados: $\mu = \bar{r} \times 252$.
   - Matriz de covarianza anualizada: $\Sigma_{\text{LW}} = \text{LedoitWolf}(R) \times 252$.
3. **Verificación de factibilidad (GMVP):**
   - Antes de maximizar retorno, se resuelve el **Portafolio de Mínima Varianza Global (GMVP)** sujeto a $\sum w_i = 1$ y $0 \le w_i \le \text{max\_weight}$.
   - Si `risk_level` es menor que la volatilidad mínima alcanzable, la API responde `HTTP 422` indicando el límite exacto.
4. **Optimización convexa (SLSQP):**
   - Se maximiza $\mu^T w$ sujeto a $\sum w_i = 1$, $0 \le w_i \le \text{max\_weight}$ y $\sqrt{w^T \Sigma_{\text{LW}} w} \le \text{risk\_level}$.
5. **Limpieza numérica y respuesta (`app/schemas.py`):**
   - Pesos menores a $10^{-6}$ se llevan a `0.0`, se ajusta la suma exacta a `1.0` y se retorna `{"optimal_portfolio": {ticker: weight}}`.

---

## 2. Por qué se eligió este optimizador

- **Markowitz Media-Varianza (Long-Only):** Problema convexo con óptimo global único, determinista y rápido (milisegundos con `SLSQP`).
- **Contracción de Ledoit-Wolf (`sklearn.covariance.LedoitWolf`):** En universos de ETFs correlacionados (como `SPY`, `QQQM`, `FTEC`, `SOXX`), la covarianza muestral amplifica errores de estimación (*error maximization* de Michaud). Ledoit-Wolf regulariza la matriz sin hiperparámetros manuales.
- **Por qué no Black-Litterman o CVaR:** Black-Litterman requiere capitalizaciones de mercado y *views* subjetivas ausentes en el CSV; CVaR (Rockafellar-Uryasev) es más sensible a colas en muestras cortas y más costoso computacionalmente por petición.

---

## 3. Stack Tecnológico y Despliegue

| Componente | Tecnología | Rol |
| :--- | :--- | :--- |
| **Lenguaje** | Python 3.14 | Runtime principal |
| **Framework API** | FastAPI + Pydantic | Endpoints REST y validación de esquemas |
| **Servidor ASGI** | Uvicorn | Ejecución local en `127.0.0.1:8000` |
| **Cálculo y Optimización** | NumPy, Pandas, SciPy (`SLSQP`), scikit-learn (`LedoitWolf`) | Procesamiento de CSV y optimización convexa |
| **Pruebas** | Pytest + HTTPX (`TestClient`) | Suite automatizada y casos de borde |
| **Exposición Pública** | Tailscale Funnel | Proxy inverso HTTPS gratuito en puerto `443` |

### Ejecución Local (sin contenedores)
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -v
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Exposición Pública vía Tailscale Funnel
```powershell
tailscale funnel --bg 8000
```
- **URL Pública:** `https://yseverino.tail7a88f6.ts.net`
- **Ejemplo cURL:**
  ```bash
  curl -X POST https://yseverino.tail7a88f6.ts.net/optimize-portfolio \
    -F "file=@base/returns.csv" \
    -F "risk_level=1.0" \
    -F "max_weight=0.15"
  ```

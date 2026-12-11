# Unified Async LLM Client

Cliente asíncrono unificado para **OpenAI** y **Anthropic**, escrito en Python 3.12. Expone una sola interfaz para generar respuestas completas o consumir tokens en streaming, valida la entrada con Pydantic y convierte los errores de los proveedores en respuestas controladas.

## Características

- **Intercambiabilidad**: `AsyncLLMManager` elige el proveedor según `LLM_PROVIDER`.
- **Async de punta a punta**: usa `AsyncOpenAI` y `AsyncAnthropic`; ninguna llamada bloquea el event loop.
- **Streaming real**: `stream()` es un generador asíncrono que hace `yield` de cada fragmento apenas llega.
- **Validación con Pydantic**: roles válidos, contenido no vacío, temperatura entre 0 y 2, `max_tokens >= 1` y `top_p` entre 0 y 1.
- **Manejo de errores**: autenticación, rate limit, red/timeout y errores 5xx, con reintentos y backoff exponencial.

## Estructura

```
.
├── schemas.py          # ChatMessage, ModelConfig, Usage, ModelResponse
├── clients.py          # BaseLLMClient, OpenAIClient, AnthropicClient, AsyncLLMManager
├── main.py             # Script de validación (generate + stream)
├── tests/test_clients.py
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

## Requisitos

- Python 3.12
- Una API key de OpenAI o de Anthropic

## Instalación

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Completá el `.env` con la key del proveedor que vayas a usar:

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

Para usar Anthropic:

```dotenv
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

## Variables de entorno

| Variable | Obligatoria | Descripción |
| --- | --- | --- |
| `LLM_PROVIDER` | No | `openai` o `anthropic`. Por defecto `openai`. |
| `OPENAI_API_KEY` | Si `LLM_PROVIDER=openai` | API key de OpenAI. |
| `ANTHROPIC_API_KEY` | Si `LLM_PROVIDER=anthropic` | API key de Anthropic. |
| `LLM_MODEL` | No | Modelo a usar. Default: `gpt-4o-mini` o `claude-3-5-haiku-latest` según el proveedor. |
| `LLM_TEMPERATURE` | No | Temperatura, 0 a 2. Default `0.7`. |
| `LLM_MAX_TOKENS` | No | Máximo de tokens de salida. Default `1024`. |

## Ejecutar el script de validación

```bash
source .venv/bin/activate
python main.py
```

El script hace dos llamadas con la pregunta **"¿Qué es la entropía?"**:

1. `generate()`: espera la respuesta completa e imprime el contenido y el uso de tokens.
2. `stream()`: imprime los tokens a medida que llegan e informa el tiempo hasta el primer token.

Si falta la API key, el script muestra un error de configuración y sale con código 1. Si `LLM_TEMPERATURE` o `LLM_MAX_TOKENS` tienen un valor inválido, también muestra un error de configuración. Si la API falla, el error se informa sin traceback (ver sección siguiente).

## Uso programático

```python
import asyncio

from clients import AsyncLLMManager
from schemas import ChatMessage

messages = [
    ChatMessage(role="system", content="Responde de forma breve."),
    ChatMessage(role="user", content="¿Qué es la entropía?"),
]


async def main() -> None:
    manager = AsyncLLMManager()  # lee .env / variables de entorno

    response = await manager.generate(messages)
    if response.ok:
        print(response.content)
        print(response.usage)
    else:
        print(f"Error: {response.error} (retryable={response.retryable})")

    async for token in manager.stream(messages):
        print(token, end="", flush=True)


asyncio.run(main())
```

## Manejo de errores y reintentos

| Situación | Resultado |
| --- | --- |
| Rate limit (429), error de red o timeout, 5xx | Hasta 3 intentos con backoff exponencial (0.8 s, 1.6 s). |
| API key inválida (401), request inválido (400) | Sin reintento; error inmediato y controlado. |
| `generate()` agota los reintentos o falla | Devuelve `ModelResponse` con `error` y `retryable`, nunca lanza la excepción del SDK. |
| `stream()` agota los reintentos | Lanza `LLMError`, que `main.py` captura. |
| `stream()` falla después del primer token | No se reintenta: repetir la petición duplicaría texto ya entregado. |

Los reintentos propios se hacen con `max_retries=0` en los SDKs para no duplicar la política de retry.

## Decisiones de diseño

- **Una sola interfaz**: `BaseLLMClient.generate()` y `stream()` son el contrato; cada proveedor solo implementa la traducción a su SDK.
- **Template method**: `generate()` y `stream()` viven en la base y envuelven `_generate()`/`_stream()` de cada proveedor, así los reintentos y el manejo de errores se escriben una sola vez.
- **`generate()` no lanza errores de proveedor**: devuelve un `ModelResponse` estructurado con `error`, lo que simplifica el consumo desde un loop principal.
- **Streaming con errores tipados**: un generador asíncrono no puede "devolver" un `ModelResponse` sin romper la semántica de tokens, por eso `stream()` lanza `LLMError`.
- **Anthropic y mensajes de sistema**: el SDK de Anthropic recibe los mensajes `system` como parámetro aparte; `AnthropicClient` los extrae y une.
- **Temperatura en Anthropic**: Anthropic acepta 0 a 1, mientras que el esquema compartido valida 0 a 2. El cliente recorta el valor a 1.0 para Anthropic.
- **Tipos normalizados**: ambos proveedores devuelven `ModelResponse` y `Usage` con los mismos nombres de campo.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Los tests cubren validación de schemas, selección de proveedor, configuración faltante, error estructurado y la política de reintentos.

## Limitaciones

- No incluye tools, imágenes ni modo JSON; el foco es texto.
- El streaming no devuelve `Usage`, porque no todos los SDKs lo exponen de forma uniforme mientras se consume el stream.
- Los modelos por defecto pueden cambiar con el tiempo; usá `LLM_MODEL` para fijar el que tengas disponible.

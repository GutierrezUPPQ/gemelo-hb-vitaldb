# Gemelo digital de la hemoglobina perioperatoria (VitalDB)

Código de investigación de un prototipo de gemelo digital de la hemoglobina (Hb) perioperatoria, desarrollado y validado con la base de datos quirúrgica abierta VitalDB. El artículo que lo describe está en evaluación; la cita se agregará aquí cuando se publique.

El gemelo combina un modelo semimecanístico de la masa de hemoglobina y del volumen intravascular (pérdida intraoperatoria, dilución por fluidos, transfusión, pérdida postoperatoria aparente y recuperación aparente) con un término de discrepancia correlacionado en el tiempo. Cada hemoglobina medida actualiza el pronóstico del paciente por muestreo de importancia, y el gemelo entrega la distribución predictiva de la siguiente medición y la probabilidad de que sea menor de 8 g/dL.

Es un prototipo de investigación: no es un dispositivo médico ni debe usarse para decidir sobre pacientes.

## Datos

Se usan solo datos abiertos y anonimizados de VitalDB (Seoul National University Hospital, 6388 cirugías no cardíacas, 2016-2017), descargados desde la API pública `https://api.vitaldb.net` (tablas `cases` y `labs`). No se usan datos de pacientes de los autores ni de su institución. Cite el conjunto de datos como:

- Lee HC, Park Y, Yoon SB, Yang SM, Park D, Jung CW. VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients. Sci Data. 2022;9:279. doi:10.1038/s41597-022-01411-5

## Instalación

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Probado con Python 3.13, JAX 0.12, NumPy 2.5, SciPy 1.18, pandas 3.0, scikit-learn 1.9 y matplotlib 3.11 (versiones en `requirements.txt`). Funciona en CPU. Con 2 núcleos, el análisis sin bootstrap tarda alrededor de dos horas y cada réplica del bootstrap de parámetros, algo más de dos minutos (unas cuatro horas para 100 réplicas); `--bootstrap 0` lo omite.

## Ejecución

```bash
python ejecutar_analisis.py --salida resultados --bootstrap 100
```

El programa descarga los datos (si no están en `resultados/datos/`), arma la cohorte, ajusta los modelos v0.1 y v0.2 en la cohorte de desarrollo, genera los pronósticos secuenciales en la cohorte de validación, entrena los comparadores (gradient boosting con calibración conformal, último valor corregido y regresión logística con el último valor), hace la validación interna-externa, los análisis de sensibilidad y el bootstrap de parámetros, y escribe:

- `resultados_manuscrito.json`: todos los números del artículo y del material suplementario;
- `pronosticos_validacion.pkl`: cada pronóstico de la cohorte de validación con todos los métodos;
- `Figura_1.tif` a `Figura_3.tif` (1000 ppp) y `Figura_S1.tif` a `Figura_S3.tif` (600 ppp), en RGB.

Los resultados del artículo se obtuvieron ejecutando estas mismas funciones por etapas, con los resultados intermedios guardados; la partición, los puntos de Sobol y los remuestreos usan semillas fijas en el código.

## Estructura

| Archivo | Contenido |
|---|---|
| `gemelo/datos.py` | Descarga de VitalDB, criterios de selección, volumen sanguíneo de Nadler, partición aleatoria por paciente |
| `gemelo/modelo.py` | Modelo semimecanístico, priors, verosimilitud marginal simulada (t de Student multivariada con discrepancia), ajuste por L-BFGS-B y bootstrap de parámetros |
| `gemelo/pronostico.py` | Actualización bayesiana secuencial, pronóstico un paso adelante y trayectorias predictivas |
| `gemelo/comparadores.py` | Gradient boosting (media, cuantiles y clasificador) con hiperparámetros por validación cruzada agrupada y calibración conformal |
| `gemelo/metricas.py` | Exactitud, cobertura, pérdida de cuantiles, CRPS, calibración, recalibración, curva de decisión y bootstrap por paciente |
| `gemelo/figuras.py` | Figuras del artículo y del material suplementario |
| `ejecutar_analisis.py` | Flujo completo del artículo |

## Uso de inteligencia artificial

El código fue desarrollado y ejecutado con asistencia de un modelo de lenguaje (Claude, Anthropic; modelos Opus 5.5 y Fable 5.2) bajo la dirección del primer autor, que lo revisó. Los autores son responsables de él. Ver la sección de métodos y la declaración sobre el uso de IA del artículo.

## Autores

Claudio Luis Gutiérrez Vásquez y María Paz Cabezas Freitte, anestesiólogos, Hospital de Quilpué (Chile). Contacto: clgutierrez.med@gmail.com

## Licencia

Código bajo licencia MIT (ver `LICENSE`). Los datos de VitalDB se rigen por sus propias condiciones de uso.

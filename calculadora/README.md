# Motor del gemelo digital de la hemoglobina perioperatoria (v0.2)

Motor en JavaScript del gemelo digital descrito en el manuscrito «Gemelo digital de la hemoglobina perioperatoria con actualización bayesiana secuencial: desarrollo y validación en una base de datos quirúrgica abierta». Pronostica la siguiente hemoglobina (Hb) de un paciente quirúrgico, con su incertidumbre, y se actualiza con cada medición.

**Uso en investigación.** El modelo se desarrolló con datos de un solo hospital coreano (VitalDB, 2016-2017) y no tiene validación externa. No es un dispositivo médico ni está validado para decisiones clínicas.

## Archivos

| Archivo | Qué es |
|---|---|
| `motor_gemelo_hb.js` | El motor. Sin dependencias; funciona en el navegador (`window.GemeloHb`) y en Node (`require`). |
| `parametros_gemelo_hb_v02.json` | Parámetros poblacionales estimados en la cohorte de desarrollo (2.496 pacientes), los 4.096 puntos de Sobol, los centros del sangrado no anotado y la recalibración. |
| `calculadora_gemelo_hb_sin_conexion.html` | La calculadora completa en un solo archivo: se abre con doble clic, sin internet. |
| `index.html` | La misma calculadora para publicarla en un servidor junto al motor y los parámetros. |
| `ejemplo_node.js` | Ejemplo mínimo de uso desde Node. |
| `validacion/` | Pronósticos de referencia calculados con el código de análisis en Python y el script que los compara con el motor. |

## Uso rápido

```js
const fs = require('fs');
const G = require('./motor_gemelo_hb.js');
G.cargar(JSON.parse(fs.readFileSync('parametros_gemelo_hb_v02.json', 'utf8')));

const x = G.construirX({ sexo: 'F', talla: 156, peso: 58, hb0: 11.6, ane_h: 6, sangrado: 1800,
  especialidad: 'General surgery', abordaje: 'Open', cristaloide: 4000, coloide: 500, gr: 2, pfc: 0, pcr72_mg_dL: 18 });
const obs = [{ t: -0.5, hb: 9.7 }, { t: 4, hb: 9.9 }, { t: 22, hb: 8.9 }, { t: 46, hb: 8.5 }];

const m = G.mezcla(x, obs, [70]);   // distribución predictiva a las 70 h
const r = G.resumen(m, 0, 8);       // r.q: cuantiles 2,5/10/25/50/75/90/97,5 %; r.pMenor: P(Hb < 8)
G.recalibrar(r.pMenor);             // probabilidad recalibrada
```

`node ejemplo_node.js` imprime una mediana de 8,50 g/dL a las 70 h (intervalo del 95 %: 7,14 a 9,95), una P(Hb < 8) de 21,8 % sin recalibrar y de 13,5 % recalibrada.

## Entrada

Tiempo en horas desde el término de la anestesia (negativo durante ella).

| Campo | Unidad | Nota |
|---|---|---|
| `sexo` | `'M'` o `'F'` | Solo para el volumen sanguíneo (Nadler). |
| `talla`, `peso` | cm, kg | |
| `hb0` | g/dL | Hb preoperatoria. |
| `ane_h` | h | Duración de la anestesia (mayor que 0). |
| `sangrado` | mL | `null` si no está anotado: se usa la mediana de `especialidad` y `abordaje` con más incertidumbre. |
| `especialidad` | texto | `'General surgery'`, `'Thoracic surgery'`, `'Urology'`, `'Gynecology'` (otro valor usa la mediana del abordaje). |
| `abordaje` | texto | `'Open'`, `'Videoscopic'` o `'Robotic'`. |
| `cristaloide`, `coloide` | mL | Intraoperatorios. |
| `gr`, `pfc` | unidades | Glóbulos rojos y plasma intraoperatorios. |
| `pcr72_mg_dL` | mg/dL | PCR máxima en las primeras 72 h; `null` usa la mediana (8,7 mg/dL). Si tu laboratorio informa mg/L, divide por 10. |

Las mediciones de Hb van como `[{t, hb}]`. El modelo no incluye transfusiones, fluidos ni hierro del postoperatorio.

## Salida

- `mezcla(x, obs, tiempos)`: la distribución predictiva de una nueva medición en cada tiempo, condicionada a `obs`. Es una mezcla de 4.096 t de Student (pesos `W`, centros `C`, escalas `S`, grados de libertad `gl`) y trae el tamaño muestral efectivo `ess`.
- `resumen(m, g, umbral)`: media, cuantiles exactos y P(Hb < umbral) en el tiempo `g`.
- `bandas(m)`: cuantiles en todos los tiempos por simulación (20.000 extracciones comunes a todos los tiempos, para curvas suaves).
- `estado(x, m)`: pérdida intraoperatoria estimada, pérdida postoperatoria aparente, retención de cristaloide y semivida de la recuperación aparente (mediana, percentiles 10 y 90, media). Son parámetros efectivos y cambian poco con las Hb del paciente.
- `recalibrar(p)`: recalibración logística estimada en desarrollo para Hb < 8 g/dL en la siguiente medición. Para otros umbrales, usa la probabilidad sin recalibrar con cautela: tiende a sobreestimar el riesgo.

## Validación del motor

`node validacion/validar.js` compara el motor con la función `pronostico.trayectoria` del código de análisis (versión exacta, sin simulación) en 30 pacientes de validación, 4 momentos de corte y 934 pronósticos. Diferencias máximas: 1·10⁻¹³ g/dL en la media, 3·10⁻¹⁵ en P(Hb < 8), 3·10⁻⁸ g/dL en los cuantiles y 1·10⁻¹⁴ (relativa) en el estado latente. Las bandas simuladas se apartan de los cuantiles exactos en 0,03 g/dL o menos hasta el día 7.

## Desempeño del modelo

La exactitud del gemelo se describe en el artículo que lo presenta, hoy en evaluación; la cita y las cifras se agregarán cuando se publique. El gemelo no mejora la detección de una Hb < 8 g/dL respecto del último valor medido y no debe usarse para decidir sobre pacientes.

## Datos y licencia

Parámetros estimados con VitalDB (Lee HC et al. Sci Data 2022;9:279; PhysioNet, doi:10.13026/czw8-9p62; licencia CC BY 4.0). Código bajo licencia MIT (archivo `LICENSE`). El motor y la calculadora se programaron con asistencia de un modelo de lenguaje (Claude, Anthropic).

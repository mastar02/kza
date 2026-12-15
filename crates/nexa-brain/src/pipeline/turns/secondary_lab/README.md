# Consulta de luz recuperada entre dos salas

**Experimento de prueba del 15 de diciembre de 2026.** La
[política de recuperación vigente](../../../../../../docs/runbooks/2026-12-13-confiabilidad-voz-y-casa.md#recuperación-entre-salas)
exige el nombre desde la primera lectura. La
[excepción de consulta breve](../../../../../../docs/runbooks/2026-12-13-confiabilidad-voz-y-casa.md#pregunta-breve-con-activación-acústica)
excluye expresamente el rescate entre salas. Este piloto solo se compila
con `cfg(test)` en la biblioteca. No hay opción de despliegue.

## Reproducción

Desde la raíz del repositorio de desarrollo, con los recursos normales
de pruebas Rust, ejecutar lo siguiente.

```sh
cargo test --locked -p nexa-brain --lib -- secondary_lab --nocapture
cargo clippy --locked -p nexa-brain --tests -- -D warnings
```

[Los casos](cases.rs) usan PCM sintético y transcripciones guionadas. El
[doble](stubs.rs) comprueba que las dos lecturas reciban el mismo PCM,
en español, en modo `Command`, sin indicaciones ni palabras sugeridas.
Home Assistant y ambos destinos del modelo de conversación apuntan a
un servidor local simulado. Cualquier POST hace fallar la prueba. No se
conecta un servicio de memoria. Se comprueban la respuesta entregada al
sintetizador simulado, la ausencia de historial y el cierre del seguimiento.

## Hipótesis y resultado

En la prueba de referencia se entrega «¿Cómo está la luz del living?» a
la admisión habitual. Se descarta tras una lectura. El [candidato](../secondary_lab.rs)
permite una segunda lectura si la captura recuperada sigue vigente y la
primera frase es exactamente esa consulta sobre una sala. También admite
«del hall», «del escritorio» y «de la cocina». Ignora mayúsculas. Conserva
los signos de interrogación y las tildes. La segunda lectura debe agregar
únicamente «Nexa, » al inicio y coincidir en el destino tipado por la
gramática. En ese caso usa la consulta local de luz y la reproducción
habituales, sin pasar por el despachador de acciones.

En Linux, para `a98df82b`, pasaron las cinco pruebas y Clippy. Los conteos
se obtienen de las expectativas verificadas en la matriz fija.

| Recorrido | Intentos | Sin STT | Una lectura | Dos lecturas | Respuestas | POST |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control de la primera frase | 1 | 0 | 1 | 0 | 0 | 0 |
| Matriz del piloto, incluida una repetición del mismo ID | 72 | 24 | 16 | 32 | 6 | 0 |

La matriz incluye rechazos deliberados, silencios, citas, otros nombres,
órdenes, discrepancias, pérdida de conexión, revocación de la reserva,
cambio de época, reloj regresivo y agotamiento del plazo. Los totales
validan el comportamiento de los controles. No estiman precisión acústica,
tasa de falsos positivos ni ganancia sobre la instalación.

## Costos y límites

- La segunda lectura cambia el ancho de búsqueda de 5 a 1. Repite el
  mismo modelo y puede repetir sus errores. El cliente espera hasta
  650 ms, dentro de los 10 s desde la detección. El vencimiento no
  garantiza que un servidor de inferencia ya haya liberado la GPU.
- A 16 kHz mono en f32 se copia un máximo de 448 000 bytes extra por
  lectura. Los ejemplos de dos segundos usan 128 000 bytes. Faltan
  mediciones de latencia y contención con inferencia real.
- La reserva revocable, la pareja de salas y la ausencia de otra voz
  son datos del doble. `AudioUtterance` no acredita por sí solo esos
  tres extremos. Un indicador de recorte negativo tampoco descarta
  todas las citas truncadas. No se identifica al hablante ni se consulta
  la revisión privada para llenar esos vacíos.
- Antes de considerar una propuesta operativa harían falta evidencia
  fiable de esas condiciones, evaluación local de falsos positivos y
  una decisión explícita sobre el cambio de política. Los ensayos de
  este directorio no modifican las autorizaciones domésticas.

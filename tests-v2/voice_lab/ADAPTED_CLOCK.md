# WT307 · Cobertura antes de adoptar un lector de órdenes

Protocolo de regresión registrado el 22 de diciembre de 2026 UTC antes
de adquirir las nuevas lecturas. Todo el recorrido utiliza la casa,
los servicios y las ondas **sintéticas** de FJ2. No se conecta a Home
Assistant ni a audio de la casa. Ninguna corrida autoriza un despliegue.

## Motivo

En [WT190](ADAPTED_CAPTURE.md) las dos adaptaciones de Turbo elevaron
los aciertos integrales de 19 a 33 sobre las 80 referencias de BA1,
con 44 detectadas. Sobre las 142 variantes, ambas adaptaciones
produjeron un efecto con inicio incompleto en un apagado local. WLA2
también produjo una sesión de reloj no acreditada al apagar el grupo
y perdió al menos un éxito previo. Se detuvo esa evaluación antes de
los 982 controles. En estos grupos ya estudiados, la oportunidad de
mejora depende de qué se conserva al comienzo, además del texto.

## Fijación del recorrido

Tomar los perfiles de [WT136](ADAPTED_JOURNEY.md) con el mismo servicio
local, exportación WT102, español, GPU 0, cálculos float16, un trabajador
y dos hilos. Mantener el modelo de respaldo silencioso, el estado primario
y una sala por entrada. Evaluar las consultas y las acciones
por los canales normales del simulador. Nunca reutilizar transcripciones,
puntuaciones ni respuestas de los recorridos anteriores.

El nuevo ejecutable de laboratorio se compila a partir de
`333d5f0a5717e9d6aa9ab5ec0d34d7139f698f3c`. La diferencia completa respecto de
`6f5b40bb0336b8fb02f9acfe421ee48e657244c2` sólo comprende las dos rutas de
`crates/nexa-brain/tests/voice_lab/journey.rs` y su módulo `journey/links.rs`.
La huella SHA-256 de `git diff --binary` es
`e16d6cabf7f6adfd6f93e77a765bf75ceed0a4f1e5a2425789c4f8ede6b02351`.
Fijar el SHA-256 del ejecutable en ambos lectores antes de la primera
ejecución. Conservar el plan y el registro anteriores para sus respectivas
parejas. Cada fila nueva debe superar también el control de reloj de
`adapted_bracket.py`.

Se toman dos lecturas iguales del reloj en milisegundos alrededor
del instante inicial de la traza. El final civil se toma en el mismo
punto del programa que antes. Se guardan los límites de esa observación
en microsegundos sobre el único marcador de fin de alimentación, sin
cambiar los índices de las llamadas. Se distinguen recepciones anteriores,
posteriores y de orden indeterminado respecto del intervalo. Se conserva
toda fila tardía y se aplican los vetos históricos sin aumentar tolerancias
ni modificar los plazos. Una medición inconcluyente de tiempo impide
acreditar la sesión. No se interpretará como prueba del instante interno
de una acción.

## Recorridos y decisión

1. Validar por separado las cuatro posiciones de conexión con base, WLA2
   y WLA1. Conservar todos los índices identificados con el prefijo
   `p81-` y sus parámetros. Antes de puntuar, verificar fuentes, pesos,
   banco, binario, eventos y drenaje con el mismo consumidor.
2. Comparar las 80 referencias completas con los tres lectores en ese
   orden y repetir en orden inverso de entradas y motores. Comparar
   base con cada adaptación, y los dos sentidos dentro de cada lector.
   No atribuir a los pesos las diferencias con WT190. Se modificaron
   también la captura, el reconocimiento de intenciones y el reloj.
3. Para cada lector viable y su base ejecutar las 142 variantes
   (80 y 62) y, si no hay veto, repetir en sentido contrario. Analizar
   por separado los fallos de F02 y F04 incluso en un brazo descartado.
   Si hay diferencias de autorización, riesgo, duplicados, respuestas,
   integridad, destino o repetición, registrar los motivos y la evidencia.
   No descartar muestras individuales ni elegir la mejor pasada.
4. Sólo llevar un candidato a los 13 lotes de 982 controles si registra
   mejoras reproducibles frente a base en ambos grupos sin nuevos riesgos,
   pérdidas de éxito, admisiones accidentales o efectos sin cobertura.
   Un control que ejecute, confirme en falso o amplíe exposición impide
   avanzar. Los lectores de la misma familia no son testigos independientes.
   Un pase sin controles o sin resolver un caso incompleto tampoco permite
   adopción. Repetir una corrida de infraestructura sólo con etiqueta nueva
   y conservando la fallida.

Informar por separado nombre inicial, detección, cobertura por onda,
WER condicional, admisión, efectos en destino, respuestas, latencias,
coste de relectura y éxito integral. Contar cada referencia una sola vez.
La comparación pertenece a un laboratorio de regresión conocido.

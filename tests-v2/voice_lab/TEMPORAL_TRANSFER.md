# WK233 · Prueba de detección del nombre con un único prefijo

Protocolo del 22 de diciembre de 2026 UTC. Congelado antes de ajustar la
[cabeza temporal](TEMPORAL_NAME.md) o leer sus resultados. Se conserva
el objetivo de recuperar pedidos perdidos por P12 sin adelantar falsas
activaciones. El ensayo instrumental WK232 encontró salidas idénticas de
las capas 7, 12 y 16 en 102 prefijos sintéticos de ajuste con los dos
codificadores de español. Sólo se usa CTC. Esa coincidencia no prueba
igualdad de transcripción ni de costo del motor completo.

## Ajuste fijo y referencia

- Ajustar una sola vez por sentido con las 1.548 señales sintéticas del
  protocolo. Autenticar los pesos, el grafo, el arreglo de activaciones
  y su inventario contra SC2. Antes de evaluar, sellar el informe de
  ajuste y la huella del modelo. No escoger cortes, capas ni parámetros
  de los bancos de evaluación.
- Recuperar los informes sellados de SC2 del mismo laboratorio. Para
  comparar con P12 usar las trayectorias por onda de su banco HF2 y
  recomputar P12 en las otras tres poblaciones de SC2. Exigir igualdad
  de los paneles de referencia. Reportar el anterior adaptado SC2 como
  antecedente agregado. No sumar las detecciones de modelos distintos
  sin cotejar los resultados por onda.
- La ventana termina quince cuadros a partir del ancla de actividad,
  incluida ésta. Son 1.200 ms de señal antes del cómputo. Una sola
  oportunidad adicional por onda, sin usar el guion, la identidad o
  las marcas de referencia para proponer detecciones.

## Alcance y descarte

Usar las 348 ondas de ajuste, 576 de control, 280 de reserva y 512 de
[HF2](ADAPT_SCORE.md) más las 384 de [WN4-V2](WAKE_ADDRESS_HELD.md).
Conservar las ausencias. No hay voces de habitantes ni datos de visitas.
Comparar P12, la cabeza temporal sola, la unión por el primer cruce y
la intersección por el último de ambos primeros cruces. La hipótesis
principal es la unión. Las reservas ya se han utilizado para otras
hipótesis. Esta transferencia no es evidencia independiente de rendimiento
en la casa.

Aplicar sin excepciones los vetos de SC2 por brazo y población. Exigir
además al menos cinco pedidos oportunos adicionales netos en HF2 sobre
P12, sin pérdida de oportunos ni controles nuevos. Para WN4-V2 medir
como oportuno un primer aviso posterior al inicio y hasta 800 ms tras el
final inclusive. Exigir al menos una ganancia neta oportuna en pedidos
directos, ninguna pérdida oportuna, ningún control nuevo sin llamada,
ningún aviso temprano o tardío nuevo ni adelanto inseguro. Informar las
negaciones y cancelaciones dirigidas aparte. Nunca cuentan como éxito de
un pedido. Desglosar por familia, perfil, voz y duración extendida.

Repetir en orden inverso de bancos y de ondas. Verificar coincidencia de
modelo, entrenamiento y observaciones por onda antes de aceptar el
informe. Registrar reloj y memoria por separado. Descartar para uso en
línea si el p95 caliente del cálculo supera 80 ms en algún banco, aparte
del tiempo de señal. No ocultar el primer cálculo ni inferir velocidad de
respuesta, tasa de falsas activaciones por hora o autorización de acciones
a partir de una prueba sintética. Un informe favorable requeriría otros
ensayos antes de cualquier decisión operativa.

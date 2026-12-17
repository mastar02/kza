# WN2 · Clasificación causal del comienzo de una petición

**Estado propuesto** el 17 de diciembre de 2026 UTC. Se fija antes de
ajustar pesos. La hipótesis es que un modelo con memoria desde el
principio puede separar un vocativo y una orden de los mismos sonidos
citados por otra persona. Interesa la separación **antes de que venza
la única oportunidad** de [WN1](WAKE_SEQUENCE.md), en particular en
los siete apagados literales ausentes de BA15. Se descarta usar el
resultado como permiso, como texto reconocido o como intención.

## Ajuste y comprobación interna

Exigir dos réplicas íntegras de [WLA2](WHISPER_CONTRAST.md) y de los
[pares adicionales](WAKE_SEQUENCE_PAIRS.md). Aplicar los verificadores
de ambos conjuntos sobre las mismas fuentes. El primer par procede de
`97f3b890f36f2914d522b498a523a971f56edaff` y el segundo de
`51e8dc59ef9d949ae82df86d21e5b28485feb18e`. SHA-256 respectivos

```
68e55aed209e1ac7670a489db11b77db46edc2ca173d741fb37505a741cdd56b
2a8b9531bb8e5ed29c7d34b27a4675ddf87db77cbb7f6524b77213e836d4f5cc
```

Mantener las 54 combinaciones de cada destino juntas. Separar por índice
de grupo desde cero. Reservar 0, 7, 14, 21, 28 y 35 para diagnóstico
(324 ondas). Las 2.916 restantes determinan los únicos parámetros de
ajuste. Mantener el orden de los dos bancos hasta barajar. Las tres
voces, las fórmulas y las pausas se comparten. No presentar la reserva
interna como hablantes nuevos.

* Mono S16LE a 16 kHz, división por 32.768. Sólo en estos dos bancos,
  completar con ceros a la derecha hasta el siguiente cuadro de 1.280
  si hace falta. No añadir voz ni realizar aumentos. Aplicar el mismo
  frente de [LM1](mel_causal.py) desde el inicio. Cuatro pasos por
  cuadro, 24 bandas por paso de 20 ms, sin ventana centrada. Media y
  desvío poblacionales por banda en f64 sobre los pasos de ajuste,
  mínimo 0,000001. Convertir parámetros a f32 y recortar los cocientes
  a ±6 en f32. Sin estadísticas de la onda futura.
* [Alfabeto y reglas](wake_sequence_decode.py) fijados en `74d00224`.
  Sin etiquetas temporales. Separar nombre, rival, introducción de cita,
  encendido, apagado, pago, negación, resto del objeto y retractación.
  El blanco CTC ocupa la posición cero. Dos capas GRU unidireccionales
  de 64 unidades cada una, inicio en cero, sin dropout. Proyección
  lineal de 64 a 10 y log softmax. Inicialización de PyTorch CPU con
  semilla 2026121702, sesgo inicial del blanco en −2.
* Pérdida CTC media estándar de PyTorch sobre longitudes reales sin
  la cola de relleno del lote. AdamW con tasa 0,003, betas 0,9 y 0,999,
  epsilon 1e−8 y decaimiento 0,01. Limitar la norma global del gradiente
  a 5. Cada época usa una permutación con NumPy PCG64 de la misma semilla
  en flujo continuo. Lotes consecutivos de 72, incluido el último
  incompleto. Exactamente 24 épocas. Usar exclusivamente el último
  estado independientemente de la pérdida. Registrar ambas pérdidas por
  época, versiones y huellas. Repetir desde cero y exigir igualdad
  binaria de pesos, escalas e historial antes de interpretar BA15.

## Decisión sin acceso futuro

Para probar el instante límite de WN1 usar el primer VAD ≥ 0,35 f32
en f. Leer **únicamente** hasta el final del cuadro f+15, incluido.
La salida es la masa CTC colapsada desde el principio de la señal.
Conservar repeticiones separadas por blanco. Sólo son admisibles
`name on` y `name off`, cada una con un `tail` final opcional. Un
desvío absorbe el camino y no vuelve a aceptarse. Elegir la dirección
de mayor masa si ésta alcanza 0,95. Ningún umbral alternativo, búsqueda
de sufijos, repetición del pulso ni selección de otra posición.

* Distinguir el ganador del modelo, el pulso emitible sin cruce ordinario
  hasta ese instante inclusive y la oportunidad tras la espera y el
  inicio de WN1 en f+18. No borrar pulsos por un veto posterior. Conservar
  por separado el cruce ordinario posterior al vencimiento.
* Reautenticar los 1.152 WAV, las dos réplicas y la traza de BA15 como
  en WN1. Ni las claves, ni la duración total, ni la posición anotada,
  ni la categoría, ni el historial de publicación entran al clasificador.
  Sin recortar un prefijo a partir de la etiqueta. Sin evaluar sólo las
  pérdidas. Repetir las decisiones y contrastar la inferencia secuencial
  por bloques con la del prefijo, sin usar futuro en ninguna de ellas.
* Desglosar encendidos (guiones 4, 5 y 7), apagados (0, 1, 2, 3 y 6),
  otros pedidos y los cinco grupos de controles. Registrar errores de
  sentido, los 16 apagados literales por voz y condición, los siete
  ausentes, los 192 pedidos, las exposiciones nuevas, las negativas,
  los nombres rivales y las retractaciones incluso cuando aún no era
  posible oír la retractación. Registrar el costo y la estabilidad.
  Excluir contenidos, audio, rutas privadas e identificadores del informe.

## Criterio de descarte

Descartar el brazo tal cual si no abre ninguna oportunidad correcta en
un apagado literal ausente sin cruce en toda la onda, si propone una
dirección errónea u otra intención, si expone cualquier control adicional
en el pulso o si cambia la decisión entre réplicas. Distinguir el riesgo
anticipado de las cancelaciones del resto. Mostrar también las decisiones
al final de las ondas de diagnóstico interno, para distinguir la tarea
de etiquetar frases completas de la de llegar a tiempo. Un resultado
favorable sólo justificaría un ensayo posterior de captura y verificación
independientes en simulación. Este protocolo no mide ejecución, interrupción
ni confiabilidad en la casa. BA15 ya se conoce y comparte síntesis con
otros ensayos. No es una evaluación independiente.

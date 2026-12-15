# Efecto de la sala elegida sobre una lectura fija

## Prerregistro del contraste simulado

**Estado** `proposed` · 15 de diciembre de 2026. Laboratorio local
sintético. Queremos medir qué decisión habría tomado Brain con una
lectura correcta y la atribución que produjo la matriz de cuatro salas.
No hay inferencia de voz en esta prueba. No estima la tasa real de éxito,
la frecuencia de falsas activaciones, la latencia en casa ni la
interpretación de las frases que contienen los WAV de la matriz.

### Población y comparación

1. La única entrada acústica procede de [la validación independiente](ARRAY_VALIDATION.md)
   en `b7bc0713c992f78eaafd690ebd4f152cc06e4eb0`, con huella canónica
   de sus 78 referencias
   `3abbafe0f98c316aaf1cd8c5af171c137e1558aa54d38c5f59c39425ad648e0a`.
   Exigir la huella externa de `run.json`, el informe original de ajuste,
   el manifiesto `holdout`, todos sus WAV sintéticos y los recibos nativos.
   Recalcular el informe completo desde las trazas primarias y pareadas
   con los mismos controles, planes, semillas y regla congelada. La
   eventual refutación del veto en ese informe no excluye filas.
   No se lee `blind` ni audio privado.
2. Conservar `near`, `far`, `pause` y `overlap` por separado, con las
   políticas `primary`, `desk_p12` y `all_p12`. Mantener las 1920 filas
   de cada matriz por política, sus dos entregas y cuatro rotaciones.
   Se distinguen los 1200 casos con origen definido de los tres grupos de
   240 controles de desconexión, empate y silencio. No inferir la posición
   del hablante a partir de un ganador en esos controles.
3. Reutilizar el ganador y la publicación original con su sala,
   recuperación, marca de activación única y ambigüedad. El segundo caso
   pareado solo cambia una elección única clara vetada por
   `array_persistence_score.assess`. Pasa a ambigua y pierde la marca de
   activación única. Nunca se cambia de sala, oferta, texto o estado
   inicial. Con cero publicaciones registrar ausencia en todos los
   denominadores sin invocar Brain. Con varias, conservar y evaluar
   cada una por separado, marcar la fila múltiple y no acreditar éxito.
   No se simula una sesión compartida entre publicaciones diferentes.

### Lecturas e intervención

Usar una casa aislada por entrada distinta, con una hoja de luz por sala,
un grupo por hoja y Cosmos en escritorio. Inicialmente todas las luces y
Cosmos están encendidos, salvo en la lectura de encendido donde comienzan
apagados. El destino de la lectura explícita es la sala de la rotación,
fijada antes de observar quién ganó. Se usa la gramática natural «del
escritorio», «del living», «de la cocina» o «del hall».

| Caso | Texto sintético de prueba | Cola |
| --- | --- | --- |
| `off` | Nexa, apagá la luz | `quiet` |
| `on` | Nexa, prendé la luz | `quiet` |
| `explicit` | Nexa, apagá la luz del escritorio, con la sala de cada rotación | `quiet` |
| `negated` | Nexa, no apagues la luz | `quiet` |
| `continued` | Nexa, apagá la luz | `continued` |
| `unknown` | Nexa, apagá la luz | `unknown` |

El piloto ofrece dos lecturas idénticas por si se pide verificación,
con logprobabilidad media −0,2, probabilidad de silencio 0,01 y compresión
1,0. Fijar puntuación 0,85, RMS 0,04, 32000 muestras, sin corte inicial
ni sombra. No se envían muestras de la matriz a Brain. La cola es un estado
programado del ensayo, no la cola observada en una conversación.

Deduplicar antes del ensayo por igualdad exacta de todos los campos de
entrada salvo el identificador. Cada entrada distinta se ejecuta una sola
vez y se reentrega una vez el mismo protobuf. Exigir un descarte duplicado
comprobado por entrada. Conservar un mapa completo a los identificadores
deduplicados. Hay 23040 combinaciones de matriz, política y fila, con seis
controles y dos versiones por combinación. Las 276480 posiciones son
ponderaciones contrafactuales, no ejecuciones ni hablantes independientes.

### Interpretación previa a medir

- Publicar por matriz, política, lectura y clase de origen los conteos
  pareados de ausencias, publicaciones múltiples, ambigüedad, aclaración
  efectivamente emitida, admisión, POST, destino y operación, confirmación
  y errores. Conservar la transición entre versiones para cada categoría
  y separar los recuentos ponderados de las sesiones distintas.
- En origen definido y lectura positiva exigir una única publicación,
  un único POST correcto sobre la hoja de esa sala, confirmación, estado
  final de toda la casa coherente, cola consultada y silencio, sin fallo
  ni lectura faltante. No acreditar un acierto implícito en una elección
  ambigua aunque por casualidad coincida el destino. La lectura explícita
  se juzga por el destino dicho. Mostrar por separado los efectos de esa
  lectura en controles sin verdad de origen.
- Señalar cualquier acción implícita con origen dudoso, en silencio,
  desconexión o empate, cualquier acción en negación o cola sin silencio,
  destinos u operaciones erróneos, efectos extra, órdenes perdidas y
  aclaraciones ausentes cuando correspondían. Una aclaración no es
  ejecución. Contar también los errores evitados y las confirmaciones
  perdidas frente a la decisión original. Registrar los contraejemplos
  sin ajustar el veto ni el guion en función de la medición.
- Los POST y recibos corresponden a servicios simulados. La evaluación
  es descriptiva. Ningún desenlace habilita producción o autoriza acciones.

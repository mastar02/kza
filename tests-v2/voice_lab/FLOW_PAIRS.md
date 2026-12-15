# Dos entradas sintéticas en una misma inferencia continua

## Prerregistro del 15 de diciembre de 2026

Medir si una sola pasada de Silero, banco habitual y P12 por WAV conserva
ambos cuerpos sin mezclarlos, duplicarlos ni exponer controles. Es una prueba
de publicación y cobertura acústica. No acredita palabras, permisos, acciones,
reproducción real, ocupación en tiempo de pared ni escucha durante horas.
El estado se reinicia para cada par. No se entrena ni se realiza ASR adicional.

### Selección fija

Usar exclusivamente las versiones registradas de `tune` y `guard`. Comprobar
sus SHA-256 de manifiesto y onda con `bridge_proof_inputs.bank` y las etiquetas,
voces y perfiles con `experiment.validate_bank`. Ninguna selección usa los
aciertos, activaciones o lecturas de experimentos anteriores.

- 24 pares de pedidos. Cruzar seis combinaciones de las tres voces de ajuste
  y los dos perfiles con cuatro pares de índices de frase. `(0,1)` y `(7,5)`
  contraponen encendido y apagado con el mismo locutor. `(2,4)` y `(12,9)`
  cambian de locutor al contraponer iluminación de una sala o combinar hora
  y color. Alternar la conservación del perfil entre bloques.
- 24 pares pedido y control y 24 en orden inverso. Por voz y perfil de
  ajuste, ordenar los pedidos restantes por SHA-256 de `flow-pairs-v1/ID`.
  Usar los primeros cuatro para una posición y los cuatro siguientes para la
  otra. Se usan 96 pedidos distintos. El conjunto de control usa los 48
  índices de `guard` exactamente una vez, pares al inicio e impares al final.
  Rotar sus tres voces y los perfiles cerca, lejos y pausa. Las correcciones
  15 y 16 llevan pausa. Las citas, negaciones y frases sin invocación
  permanecen como controles. Excluir `overlap` para no recortar una segunda
  voz ambiental de duración no registrada.
- Por cada par usar 4, 8, 24, 40 y 96 cuadros completos de 80 ms entre
  cuerpos redondeados hacia afuera. El último margen conserva los dos WAV
  completos. Repartir por mitades, compensando el límite inicial del segundo.
  Conservar todo el margen exterior. Mantener exactamente el PCM16 original
  de cada cuerpo, también en las pausas. Sólo reemplazar cuadros de relleno
  enteramente nulos fuera de ambos cuerpos por ruido determinista balanceado
  de ±12 unidades S16. Contabilizar esos cuadros. No normalizar, fundir,
  cambiar velocidad ni agregar palabras.
- 360 WAV mono de 16 kHz, indexados con `tune-90-NNN-G` para el lector
  sintético de `voice_lab.rs`. El índice 90 identifica este banco derivado.
  Las etiquetas de las dos entradas van por separado en `zones.jsonl`.
  Estos pares no son observaciones independientes entre márgenes.

### Medición previa a cualquier admisión

Comparar las capturas nativas habitual, H90 y subordinada con huellas externas
y una sola caché H90 de los pares. Revalidar los tres JSONL, sus informes, las
ondas, los márgenes, el orden, las trazas y los modelos. Rechazar coordenadas
ambiguas si el mismo PCM cabe en más de un comienzo alineado de la onda.
Separar los cambios de captura habitual frente a la subordinada de las nuevas
publicaciones. Mantener un recuento distinto para los seguimientos, si hay
evidencia. El lector actual los omite.

Usar los intervalos exactos de muestras `[onset,end)` de cada cuerpo. Un
recorte íntegro cubre el 100 % de un solo cuerpo y no toca el otro. Cualquier
solape de ambos se clasifica como mezcla. Un único contacto parcial se
clasifica como truncamiento. Conservar por separado las publicaciones sin
contacto. Contar duplicidad si dos recortes tocan el mismo cuerpo, incluso
si uno es parcial. No escoger a posteriori el mejor recorte.

Informar pedidos sin publicación íntegra única por posición, pérdidas frente
a la referencia a igual margen y al par largo de la misma política, mezclas,
duplicaciones y controles expuestos por cualquier contacto. Separar las
alertas de comienzo cortado, cola desconocida o continuada y falta de
verificación. No atribuir los contadores globales del WAV a una frase por
intuición. Para seguir explorando exigir cero nuevas exposiciones de controles,
mezclas o duplicados, sin perder pedidos íntegros de la vía habitual ni
sustituir sus publicaciones. Una comparación favorable no autoriza despliegue.

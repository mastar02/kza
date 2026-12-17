# WN6 · Nombre y orden sobre la secuencia de probabilidades del español

## Propuesta del 17 de diciembre de 2026 UTC

Se congela antes de medir WN6. El inventario de WN5 está disponible.
WN4 no pasó sus controles. Una representación aprendida sólo con audio
sintético puede identificar las voces del generador y fallar ante otra
voz. Se prueba si los 41 valores por instante de un reconocedor de
español preentrenado permiten distinguir el nombre, el verbo y el final.
No se les proporciona el texto de la orden. El nombre sigue siendo
«Nexa». El ensayo no decide admisión, permisos, audio a conservar ni
acciones. Sólo se permite síntesis local en el laboratorio sin conexión.

## Una diferencia medible

Conservar las [particiones, mezclas y ventanas de WN5](WAKE_COMPLETE.md)
y el mecanismo [WN5-E](WAKE_COMPLETE_WINDOW.md). Mantener incluso los
rechazos antes de la red. Congelar el inventario de 7.884 filas del
preflight de WN5 (SHA-256
`d209f45665b6599f014813c82578850179b49b1801fdf73b876a7073147109c4`).
Comprobar también la agenda completa, las ventanas aceptadas y todos los
identificadores de exposición. Ningún audio perdido por la guarda se
sustituye. El modelo nuevo y la representación cambian juntos. Una
diferencia no identifica cuál de los dos es responsable.

Usar la conversión `char` cuantizada de [CTC inicial](INITIAL_CTC.md)
en ONNX Runtime CPU 1.24.3 con dos hilos. El modelo queda congelado.
Normalizar la copia tras WN5-E con la misma media y varianza (épsilon
1e-7) de ese lector. Verificar la cuadrícula S16. Aplicar softmax estable
en f64 y redondear a f32. Conservar todos los instantes, incluido el
blanco en la posición 0. No sustituirlos por una transcripción o una
secuencia corregida. El extractor ignora clases, hablante, particiones,
guiones y tiempo hasta la activación.

## Controles de repetición

1. Extraer cada ventana cerrada dos veces en procesos independientes,
   en orden original y en orden inverso. No reutilizar cálculos entre
   ventanas. Comprobar todos los bytes en orden canónico y el vínculo
   de cada tramo con su ventana y partición. Incluir tiempos y memoria
   separados de las huellas de equivalencia. Rechazar divergencias entre
   representaciones, fugas exactas entre grupos y cambios de insumos.
2. Usar el mismo objetivo de tres clases y una red temporal que recibe
   sólo la serie de probabilidades. Dos ajustes fijos de dos hilos. Exigir
   pesos, pérdidas y diagnósticos idénticos sin elegir época o umbral.
   El protocolo del modelo se fija antes del ajuste.
3. Evaluar cada réplica en las 1.152 entradas BA15 y las 384 WN4-V2 en
   sentidos opuestos, sin intervención de un servicio real, sin recortes
   por etiqueta y sin usar el banco ciego. Comparar con los tres brazos
   originales del [evaluador de WN5](WAKE_COMPLETE_SCORE.md). Exigir
   la misma primera ventana y las mismas dos puntuaciones de WN4 al
   combinar las puertas, además de los mismos denominadores y ausencias.
   No fijar el resultado de una onda usando el de otra pasada.
4. Mantener la regla inclusiva 0,99, todos los vetos de WN5 y el requisito
   de mejora en **cada** banco sobre el brazo equivalente. Registrar por
   separado los rescates antes de la detección ordinaria, inversiones,
   controles abiertos, pérdidas de apagado y latencia. Una ganancia total
   no compensa una pérdida literal, una exposición o una inestabilidad.
   Son bancos ya examinados. Nada de esto demuestra seguridad en una casa
   ni recomienda instalar el prototipo.

## Ejecución de la extracción

Con `PYTHONPATH` apuntando a este laboratorio y al entorno CPU fijado,
`CUDA_VISIBLE_DEVICES` vacío, modo offline de Hugging Face y directorio
privado fuera de Git, ejecutar desde un checkout limpio.

```sh
python -BsuP -m wake_posterior_cache "$LAB" --replica 1
python -BsuP -m wake_posterior_cache "$LAB" --replica 2
python -BsuP -m wake_posterior_cache "$LAB" --verify "$IDA" "$IDB" --producer "$REV"
```

`IDA` e `IDB` son los sellos finales de cada proceso. `REV` es el commit
completo del productor. Conservar las entradas fuera del repositorio.

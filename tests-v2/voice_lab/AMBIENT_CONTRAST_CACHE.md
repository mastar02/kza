# PC4-C · Enmienda previa para comparar dos cachés de inferencia

**16 de diciembre de 2026.** Registrada después del bloqueo por los dos
adaptadores ONNX modificados, antes de conocer la huella o los resultados
de la caché renovada. Complementa el [protocolo original](AMBIENT_CONTRAST.md).
El primer arranque de PC4-A rechazó la caché de PC3 como correspondía.
No sustituir, transformar ni regenerar los datos históricos.

Conservar la comprobación de PC3 contra `rc27flow1/scores.json` y su
SHA-256 `5993dd541b13ab696db18cf366fa00f1ccc54da513bf1bc412b5fdf6af87217c`.
Exigir una segunda huella fija para `rc44pc4cache1/scores.json`, una vez
terminada su creación independiente. Verificar cada archivo, la integridad
interna de cada banco y las claves de la ejecución. Cada uno de los doce
lotes de PC4-A debe acreditar la **nueva** caché y su clave, incluida la
política `current` sin solicitar la sonda. No reinterpretar los archivos
asociados de una ejecución como evidencia de la otra.

## Únicas diferencias permitidas

- Los dos primeros identificadores de código en `key.adapter`, ambos con
  SHA-256 válido. Conservar el tercer identificador y el resto de la clave.
- Exclusivamente `native_wake_ms` dentro de cada registro de puntuaciones.
  Es el patrón de bits de un f32 de tiempo de inferencia, ajeno al valor de
  los detectores. En ambas corridas exigir bits u32 que decodifiquen en
  números finitos y no negativos. Contar cuadros totales y cuadros con
  bits diferentes. Informar por separado la suma en milisegundos de cada
  corrida y cotejar los tiempos registrados por cada productor con su
  propia caché. No utilizar estos tiempos como latencia de respuesta.

Exigir igualdad exacta en todo lo demás, incluidos cantidad y orden de las
360 ondas y de cada cuadro, hashes de WAV y PCM, modelos, plataforma, VAD,
primaria, banco de velocidades y P12. Una sola diferencia en los bits de una
puntuación, aunque no cambie el cruce de un umbral, invalida todo el
contraste. No aplicar tolerancia ni sustituir datos faltantes. Mantener
intactos los criterios acústicos, temporales y de elegibilidad de PC4-C.
Conservar la misma interfaz de ejecución y comprobación, registrando las
dos huellas, ambas claves y el resultado de la equivalencia en el informe.

# FT70. ¿Cuánto resuelve corregir sólo el texto?

El banco congelado BA1 tiene 1.204 ondas. FJ2 entregó una primera orden
en 312 de ellas. El resto se conserva en los denominadores históricos. Los
312 casos elegidos tienen 132 solicitudes y 180 controles. No constituyen
una muestra nueva. Este ensayo es sintético, exploratorio y sin permisos de
producción. Ninguna grabación doméstica entra en el banco.

## Intervención fijada antes de medir

Se ejecuta dos veces la onda completa con la misma inicialización de caso
de FJ2. El servicio de audio, el detector ONNX, la publicación, el sondeo del
fin de voz y el proceso de decisión vuelven a correr. La casa, el generador
de texto y la salida hablada están simulados. El motor de transcripción se
sustituye por un servicio explícito `ft70-script` sobre un socket privado.
La configuración de sala es `solo`, el generador `silent` y el fallo `none`.

- `recorded` devuelve el texto y las tres medidas de la primera lectura
  original para el PCM entregado y sus dos extensiones a la izquierda.
- `reference` devuelve las mismas medidas. Sólo si la entrega original
  está completa, reemplaza el texto por el guion de la onda. También se
  aplica a los controles. No se completan fragmentos recortados.
- El cambio de perfil por sí solo no mejora el texto. Se identifican 936
  entradas por brazo y sus longitudes. Un PCM distinto recibe NOT_FOUND.
  Se conservan los errores sin buscar otra entrega favorable.
- No se imita la duración de Whisper. Cualquier desacuerdo de posición,
  condición, detección o publicación se separa del efecto de sustituir el
  texto. Del historial sólo consta la cantidad de publicaciones previas.
  Entre las nuevas réplicas se compara además su secuencia.

El piloto usa los 16 casos de FT68 sin reserva y se excluye del resultado
principal. En los seis pares de bloques de 52 casos se alterna qué brazo
abre el par. El segundo lo recorre en sentido contrario. Cada posición
tiene un único guion original y uno intervenido. Las repeticiones y los
dos órdenes de bloque no agregan hablantes independientes.

## Reproducción y lectura

Usar el binario de prueba `voice_lab` compilado en release con
`journey-lab` y el entorno local de FJ2, sin CUDA. El programa verifica el
checkout, los activos, las huellas externas y la procedencia de los dos
libros. FT59 conserva su inventario original. El registro FJ2 ampliado
en `journey_pair.py` agrega sólo los dos ejecutables de 8f404b41 y
13bec681 respecto a e74f2c28. El lector verifica el inventario completo
antes y después de la lectura, sin alterar los índices históricos.

```sh
python -m delivery_script_run "$L" "$binary" "$sha256" pilot --preflight
python -m delivery_script_run "$L" "$binary" "$sha256" pilot
python -m delivery_script_run "$L" "$binary" "$sha256" pilot --verify "$pilot_seal"
python -m delivery_script_run "$L" "$binary" "$sha256" main --preflight
python -m delivery_script_run "$L" "$binary" "$sha256" main
python -m delivery_script_run "$L" "$binary" "$sha256" main --verify "$main_seal"
```

Conservar los sellos externos de los bloques en orden. Si se interrumpe una
corrida, repetir `--prior HUELLA` una vez por bloque completo del prefijo.
La verificación reconstruye las uniones, métricas y archivos sin arrancar
el proceso nativo. Un cambio de código, activo o plan invalida el prefijo.

Comparar sobre todo el panel las diferencias brutas en éxito completo,
decisión, respuesta, recibos y estado final, más exposiciones, efectos
accidentales y duplicados. Separar los casos comparables con cambio de
texto de los comparables sin intervención efectiva. Revisar por separado
los cuatro apagados literales entregados, los dos ausentes, el conjunto
de reserva, el resto de objetivos y los controles. Una mejora sólo en el
guion intervenido no valida ningún reconocedor ni autoriza otro umbral.

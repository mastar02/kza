# GB52 · Segunda lectura con Granite Speech 5.0 2B

## Protocolo previo al reconocimiento de BA15, 17 de diciembre de 2026 UTC

Se mide si la salida autorregresiva puede recuperar nombres y verbos
sin perder negaciones, frente a la primera lectura de Turbo. La consulta
se realiza después de conocer el resultado de [GR5](GRANITE_CTC.md).
Se mantiene íntegro su inventario de 521 ventanas de una casa simulada,
los tres modos de publicación y las dos pasadas en orden opuesto.
Los pesos y los motores no reciben transcripciones, comandos, nombres
ni grabaciones de la instalación. Los controles contienen voces
sintéticas y pueden ser activaciones peligrosas. Ningún lector genera
acciones.

* Pesos oficiales [ibm-granite/granite-speech-5.0-2b](https://huggingface.co/ibm-granite/granite-speech-5.0-2b/tree/cf467f6cc2698739019113bc71739c4663b81d80)
  en la revisión `cf467f6cc2698739019113bc71739c4663b81d80`. Archivos
  verificados, lectura sin red, `safetensors`, sin código del repositorio
  del modelo. Procesador, plantilla y solicitud de transcripción con
  puntuación de su ejemplo oficial. Sin pistas de idioma ni vocabulario.
* Máquina y versiones de [GR5](GRANITE_CTC.md), lote de uno, BF16, cuatro
  hilos de CPU y uno de interoperabilidad. Generación voraz sin muestreo,
  tope de 96 tokens incluyendo el final. Se comprueba el prefijo íntegro,
  cada máximo sobre logits finitos y el final único en la última posición.
  Se cotejan las vistas individual y por lote del mismo tokenizador.
  Los resultados truncados o con símbolos reservados antes del final
  cuentan como errores, sin rescate ni reintentos. Una discrepancia
  estructural en el prefijo, la forma o el máximo invalida la corrida.
* Se reutiliza el análisis emparejado de GR5, con la primera pasada
  como principal. El campo `seq` en el comparador designa
  la lectura candidata. El identificador del esquema, la revisión,
  el texto de la solicitud y la configuración identifican el motor.
  Se cuentan también las solicitudes sin publicación. Se informan WER,
  exactitud, prefijo de invocación, conmutación y pérdidas de negación
  y cancelación en controles. Mismos bloqueos de promoción de GR5,
  incluidos los heredados de BA15. No se optimiza sobre este conjunto.
* Tiempos por lectura y pico de RSS del proceso separados de la carga
  inicial. Contraste descriptivo entre configuraciones de hardware
  diferentes. Es un ensayo de reconocimiento condicionado a la captura.
  No mide el acierto físico, la experiencia de uso ni una muestra ciega.

En el mismo entorno privado de GR5, guardar los doce archivos del modelo
en `$L/assets/gb52` y ejecutar desde la copia de análisis con el productor
de BA15 primero en `PYTHONPATH`. La etiqueta es nueva y de uso único.

```sh
python -PsB tests-v2/voice_lab/granite_cli.py "$L" gb52-run1 --seq
python -PsB tests-v2/voice_lab/granite_cli.py "$L" gb52-run1 --seq --verify "$pin"
```

La verificación usa el resumen SHA-256 devuelto por la primera orden.
Vuelve a cargar los datos sintéticos de entrada y el procesador, comprueba
las identidades, reconstruye los textos desde los tokens y recalcula el
informe. Los logits se verifican durante la inferencia. Para replicar esa
comprobación hay que repetir la primera orden con una etiqueta nueva.

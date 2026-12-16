# Un cruce primario sin respaldo de voz

## SP1 · Prerregistro del 16 de diciembre de 2026 UTC

Estado propuesto y solo para laboratorio. En la instalación anterior hubo
144 cierres sin habla con máximo VAD por debajo de 0,20 entre 145 cierres de
ese tipo. Falta saber cuántos carecían de voz **antes** de abrir. No hay
etiquetas de intención. Una orden lejana o susurrada puede no superar un
criterio de actividad. Un silencio aparente no equivale a falta de habla.

En [LP1](LATE_PRESSURE.md) introducir un único cruce antes de la voz provocó
60 repeticiones con dos publicaciones sobre doce pedidos de primera reserva.
Los resultados de LP1 se conocen. Probar la intervención durante el cruce y
no al vencer la toma. No calibrar valores por caso.

### Receta fijada

- Reutilizar la base de LP1 `9d74becd`, con el mismo código de la prueba y
  el mismo plan `8c46976e8342befda45e5882396608514a7b1fdd379bed0350bf34977eda7d0f`.
  Comprobar también el control sin intervención con la base de producción
  `de4aa9da` y distinguir cualquier diferencia de geometría o conteo.
- En el brazo B, solo en la compilación experimental con `voice-lab`, retirar
  un candidato de la vía primaria cuando en el cuadro actual y los catorce
  anteriores no hay señal suficiente. Exigir simultáneamente en cada cuadro
  VAD válido inferior a 0,20, RMS entre cero y 0,004 inclusive y ausencia de
  actividad de captura, reserva, reproducción o seguimiento. Los 1.200 ms
  corresponden al prefijo habitual. Se usan el mínimo de evidencia de voz
  del detector de final y el nivel de la prueba de silencio con AGC.
- Empezar de cero tras una pérdida y con cada productor. Sin retardo adicional,
  registro de señal, acceso a contexto futuro ni consulta de etiquetas.
  Conservar todas las inferencias y las puntuaciones, también al vetar un
  cruce. Ninguna sustitución secundaria simultánea. Mantener los mecanismos
  de arbitraje y privacidad. Las compilaciones sin la función de laboratorio
  deben quedar intactas.
- Confrontar las 1.204 ondas sin pulso y los cinco márgenes de LP1. Comparar
  detecciones, primeras publicaciones, cobertura, pérdidas, segundas
  publicaciones y nuevos controles expuestos. Conservar los controles
  duplicados de determinismo. No informar significancia sobre duplicados.
  Cualquier cambio de capturas sin pulso, una pérdida de integridad respecto
  de la referencia natural o un control nuevo frente a esa misma referencia
  bloquea el paso siguiente. Exigir reducción de las dobles publicaciones
  sobre pedidos con pulso.
- La selección del pulso de LP1 ya exige quietud. Un veto de esos pulsos
  puede ser tautológico y su valor es comprobar la conservación posterior
  sobre la máquina real, incluidas las dos aristas del intervalo. Contar
  aparte cuántos cruces espontáneos tendría por aplicables el mismo criterio
  en las cachés originales, sin el prefijo artificial. Incluir los 360 pares
  del banco continuo. Para esa cota usar todos los cruces sin asumir
  inactividad del procesador. No generalizar a sala ni deducir una mejora
  de ASR. No promover sin medición observacional independiente. En
  particular, una corrección a un riesgo de publicación doble puede también
  recuperar una publicación de control previamente tapada por el pulso.

### Control de intervención

El testigo de LP1 inyecta un único pico en el cuadro 30 sobre 100 cuadros
a 0,001 y VAD nulo. Con el cambio activo en todas las pruebas de laboratorio
se observó el veto esperado en lugar de la detección que exige ese testigo.
Se conserva intacta la prueba de referencia y se aísla SP1 con la variable
**de compilación** `NEXA_LAB_SP1=1` además de `voice-lab`. Ejecutar las
pruebas regulares sin esa variable y solo la prueba ignorada
`synthetic_late_pressure` con ella. Los ejecutables de este ensayo no son
aptos para instalación. La ruta de producción carece de la intervención.

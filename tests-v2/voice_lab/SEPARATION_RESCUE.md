# SS132 · Respaldo offline para pérdidas de activación

## Pregunta y alcance

Experimento diagnóstico propuesto el 20 de diciembre de 2026. Ya se conocen las
trazas de VD86 y las coberturas de SS98. La propuesta se registra antes de leer
con Turbo y puntuar las publicaciones adicionales. Comparte voces con otros
ensayos. No representa una validación independiente ni una autorización para
cambiar el servicio de la casa.

¿En cuántos huecos de la vía original habría una lectura útil si se separaran
las fuentes de la mezcla? ¿Cuántas frases de control quedarían expuestas, cuántos
inicios faltarían y qué respondería el intérprete simulado a cada lectura?

## Población y regla de selección

- Revalidar por su huella externa el SS98 de VD86 para cada modelo por separado.
  La vía de referencia es el detector nativo, con sus dos pasadas comprobadas.
  Las 1.536 posiciones incluyen 8 sin señal. Se mantienen los denominadores de
  768 pedidos y 760 controles observables. No se sustituyen los huecos.
- Una posición sólo aporta al experimento si la captura de referencia no publicó
  nada y la transformada sí publicó. Se toma su primera entrega, incluso si está
  recortada, hay un veto, otra posterior o la lectura queda vacía. El resto de
  las capturas originales no se vuelve a puntuar ni se cuenta como nuevo acierto.
- Como análisis conservador se excluyen incluso las posiciones donde hubo un
  cruce en alguna vía original, guarda, descarte, captura incompleta, falta de
  habla o varias entregas del separador. Ninguna regla del análisis concede
  permiso para actuar. Se conserva aparte el total de posiciones adicionales.
- Los tres nombres de modelo siguen SEPARATION_STUDY.md. Cada uno se compara
  con el mismo original. Nunca se elige un modelo por frase ni se suman los
  rescates de diferentes modelos, órdenes o salas como evidencia independiente.

## Lectura y doble de casa

Se sella la totalidad de las entradas, la selección, los recortes y el software
antes de abrir el lector local FT64 en español. Dos barridos siguen el orden de
VD86 y su inverso, en servicios independientes con lotes de hasta 312 lecturas.
Cada RPC se comprueba contra señal, orden, versión y registro del servidor.

La evaluación usa el doble FT63 de SS120, con modelo conversacional silencioso,
edad simulada de 240 ms, la duración del recorte y el estado de casa de la
política de cada objetivo. Se conservan las banderas y la transcripción de
verificación de la entrega. No se añade el nombre ni se modifica el veredicto
del detector. La matriz mantiene su identidad VD86. Se comprueban por separado
los dos órdenes y se cotejan los recibos con el binario anclado. Los términos
y el error por palabra se miden sobre las lecturas adicionales. Un efecto en
una captura incompleta no obtiene crédito de éxito íntegro.

Es una simulación retrospectiva de recortes de audio sintético ya segmentado.
El separador puede observar la onda completa. No se mide si un proceso en vivo
podría decidir a tiempo, evitar duplicados entre ventanas, identificar al
hablante correcto o cumplir el presupuesto de recursos. El resultado no mide
un efecto físico, permiso de voz, disponibilidad ni falsos positivos por hora.

## Reproducción local

El ejecutor usa el mismo entorno Linux sin red, modelos y cuenta de desarrollo
que SS120. El directorio privado queda fuera de Git. El módulo se ejecuta como
`python -BsuP -m separation_rescue_run ROOT ARM SS98_PIN`. Una opción selecciona
la etapa. Cada creación usa una ubicación nueva y exclusiva del modelo.

1. `--preflight` verifica la referencia y devuelve el sello del plan.
2. `--acquire PLAN` guarda ambas lecturas locales y devuelve el sello ASR.
3. `--verify-asr ASR` verifica los archivos sin llamar al modelo.
4. `--simulate ASR --wt TARGET` ejecuta el doble en el checkout anclado de
   SS120 y devuelve el sello del informe.
5. `--verify ASR REPORT` recompone la misma evaluación desde los recibos,
   sin abrir modelos, ejecutar el doble ni escribir resultados.

Todas las etapas pagan el coste de revalidar el manifiesto de SS98 y su origen.
La comprobación de módulos presupone un intérprete y rutas de importación de
confianza. Los directorios con señales, textos o recibos permanecen fuera del
repositorio. Sólo entran en documentación resultados agregados.

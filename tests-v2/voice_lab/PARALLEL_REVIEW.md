# RV394 · Otra hipótesis de escucha durante la revisión privada

Propuesto para laboratorio el 22 de diciembre de 2026 UTC. Este ensayo
sólo acepta el banco sintético RT55. No usa conversaciones, el servicio
de la casa, Home Assistant ni GPU. No habilita lectores de producción.

## Pregunta y límites

En CPU el cuarto lector WLA1 solo tarda más que los dos segundos de
repetición de REVIEW. Compartir con él la codificación de otro modelo
pierde aciertos. ¿Puede solaparse su lectura con la del original, sin
que la respuesta espere por ese lector y sin perder resultados previos?

- Punto de partida `63e270582784c5c7378d2bdbf3705cf704a7f15d`.
  Conservar las comprobaciones de activos, inventario, biblioteca nativa,
  fuentes y límites de [RT55](PRIVATE_SPANISH.md). Usar las 24 posiciones
  de esa selección, con sus doce pedidos y doce controles, sin recortes
  adicionales. Son muestras de regresión ya conocidas.
- Exportación WT102 sellada
  `3568e1b9891c79baa7642d98b76c02fa07eb054d5f5fca485c35961ade03be6f`.
  Cargar WLA1 localmente con Faster Whisper en CPU, int8, un trabajador,
  cuatro hilos. Español, haz uno, sin pista, VAD ni reintento. Verificar
  las decisiones contra las cuatro pasadas de CPU de RV377, cuyo fichero
  sintético de referencia tiene huella
  `010528f5cfe914ad73772fd0a0e0b8dbb0fec155a7eaffdfcdf87b206bb5c2d4`.
  Una diferencia de modelo, selección, señal o identidad invalida el par.

## Comparación

Usar en ambos brazos el mismo servicio de prueba por socket Unix privado
y el mismo RPC REVIEW de 18 s con repeticiones, lector literal y pareja
en español habilitados. Prohibir por construcción todos los demás
lectores del servicio. En A se omite WLA1. En B, el arnés toma prestado
el mismo vector al entrar en la revisión. El receptor sólo admite una
tarea, sin cola ni reintentos. No se espera por el resultado. Retirar
el permiso de la tarea al finalizar la comparación, cancelar, cerrar o
caducar. Si queda una llamada nativa en curso, descartar el resultado
tardío y mantener la plaza ocupada hasta su salida. Conservar únicamente
cuatro códigos de superficie y relojes. No cambiar la trama de respuesta
ni escribir su contenido. Comprobar el emparejamiento en memoria.

Usar A/B y B/A alternos, invertir posiciones y orden de brazos en una
segunda ejecución independiente. Cargar WLA1 antes del primer par y
medir esa carga por separado. El resto arranca en frío una vez por
ejecución. Comparar el mensaje original completo, descontando sólo su
latencia. Informar por separado diferencias en texto y metadatos, picos
y velocidades, lector literal y comparación española. Conservar las
ausencias. Contar cada posición una sola vez por sesión y medir las
discordancias entre sesiones.

## Criterio previo

Medir cobertura, coste de pared, CPU y máximo residente. Publicar p50,
p95 y p99 por rango más próximo, diferencias por pareja y números de
llegadas tardías. Contar separadamente la entrada fría y las otras 23.
Una lectura desplazada, nueva pérdida o alteración de cualquier salida
anterior, respuesta inválida, saturación, vencimiento, diferencia con
RV377 o llamada sin justificar veta el ensayo. También lo veta obtener
menos de 22 de las 24 marcas concurrentes en cualquier ejecución o que
la mediana de los incrementos por pareja en caliente supere 500 ms.
Medir dispersión sin interpretar diferencias de tiempo como causalidad.
Repetir únicamente fallos de infraestructura con identidad distinta y
conservar el fallo. Un pase habilita investigación adicional. No decide
si una frase autoriza una acción. Una cita o retirada mal leída puede
tener exactamente la misma proyección que un pedido.

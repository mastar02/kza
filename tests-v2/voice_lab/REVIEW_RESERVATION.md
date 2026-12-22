# RV442 · Reserva de CPU después de una interrupción

Hipótesis de laboratorio del 22 de diciembre de 2026 UTC, sobre
`f8984b587994e3d7ecfec6c06a0ecb5954469336`. En RV440 dos cancelaciones locales
separadas por respuestas inmediatas de ocupado agotan el cupo de cuatro
intentos. Los dos últimos despachos coinciden con el fin de la respectiva
reserva nativa menos un milisegundo. Es una frontera del doble. No se
conoce la frecuencia de ese orden de eventos en la casa.

## Qué se compara

- A usa el consumidor existente, con un único permiso nativo. El doble
  indica el motivo fijo de la negativa que emite `ReviewWhisper._operation`
  antes de adquirirlo. Conservar las mismas respuestas y marcas en todas
  las alternativas. Un despacho cuenta para la rotación aunque no se llegue
  a cargar el modelo.
- B prueba devolver crédito por una reserva denegada antes de iniciar el
  trabajo. Distinguir esa negativa de recurso agotado durante la inferencia,
  de una caída y de una cancelación. No reconocer cualquier texto del
  transporte como prueba de falta de permiso. Exigir el código y motivo
  locales exactos. Mantener como terminal el tercer ocupado y la cuarta
  interrupción efectiva. Resultan como máximo seis despachos por fila.
  No acelerar ningún reintento ni conceder preferencia de fila nueva.
- C, si está disponible, conserva los dos límites originales. Añade un
  margen de hasta un segundo antes de la última oportunidad de la fila
  que ya encontró el permiso ocupado. No demorar otras filas para ello.

Sólo se modifica el experimento compilado para pruebas. Ninguna opción
da permiso para actuar, prolongar una muestra, reactivar una sesión
o retener una solicitud al preparar una nueva generación. Siguen
vigentes los cinco segundos de inactividad, las dos caducidades y el
margen completo de dieciocho segundos de la RPC. Una interrupción del
vivo o de la política se atiende antes de cualquier otra prioridad.

## Entradas sintéticas y criterio de descarte

Repetir las 36 condiciones de RW3. Agregar, con la misma llegada de
24 filas, los costes de 5.101, 5.950, 9.000 y 13.000 ms con ambos
costes de señal. Simular cada coste y cada una de las tres formas de
llegada a los tres ritmos. Usar en todos los casos el permiso que
permanece ocupado hasta el final previsto de la inferencia cancelada.
Registrar los 600 segundos de drenaje. Controlar la identidad de las
entradas y las salidas de las cuatro etapas contra el archivo.

Ensayar aparte una fila directa con dos pulsos, el primero a +100 ms y
el segundo a +10.200, +10.201 y +10.202 ms desde la primera comparación.
Incluir los dos lados de 5.100 ms de carga, el control de liberación
inmediata y una extensión a costes mayores. Probar también llegadas
posteriores, perturbaciones contiguas y varias solicitudes competidoras.
Conservar cada combinación, incluidas las que carezcan de efecto.

Rechazar una opción si no recupera la fila de RV440, si pierde una fila
completada antes, si aumenta las cancelaciones de cualquier etapa en una
condición, o si excede seis inicios GPU o 2.250 ms reservados en una
ventana móvil de cinco segundos. Examinar por separado el trabajo anterior
al corte, el coste de drenaje, el tiempo añadido a filas ya completas y
los competidores que esperan más. La GPU es la aproximación conservadora
de RW5. Mantener los vetos por caso, incluso si el total mejora.
Cualquier promoción requiere además probar cancelación, pausa, cambio de
generación, ambos relojes y la respuesta del servicio real de prueba.
El reloj virtual y las reservas estimadas no miden coste de CPU real ni
permiten clasificar una conversación como una orden.

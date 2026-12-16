# HF4 · El piso digital en los dos canales de un XVF

## Protocolo propuesto el 16 de diciembre de 2026 UTC

HF3 encontró secuencias próximas a cero con recepción continua. No
demuestran avería ni permiten estimar cuánto se dijo en ese intervalo.
Contrastar si al mismo tiempo el otro canal de la misma lectura USB
tiene un nivel apreciable. No cambiar automáticamente de canal, ajustar
el DSP, reiniciar un equipo, retener muestras ni autorizar pedidos.

Calcular sobre evidencia estéreo simultánea que ya recoge la revisión
privada. Mantener todas las exclusiones, el calentamiento y los bloques
de [PC2](PRIVATE_STARTS.md). El cálculo se limita al subconjunto con
comparación de canales válida en el mismo cuadro. Se elimina la racha al
perder un par o la continuidad, también en un cambio de permiso. No
interpolar huecos, asignar volumen cero a ausentes ni aprovechar audio
anterior al consentimiento.

Entre los cuadros emparejados, contar aquellos cuyas 1.280 muestras del
canal activo cumplen |S16| ≤ 1. En una racha de al menos 75, contar desde
el 75 inclusive, sin recuperar los primeros 74. En esos cuadros comparar
RMS del canal opuesto con 1/32768, 0,004 y 0,012. El límite inferior es
inclusivo hacia abajo y los dos superiores son inclusivos hacia arriba.
El grupo fuerte también cuenta como elevado. El intervalo entre 1/32768 y
0,004 queda en el denominador. Una amplitud suficiente en el otro canal
no identifica voz ni descarta eco, interferencia o diferencias de procesado.

Solo devolver la proyección del protocolo hf4 al propietario local por
UDS durante un permiso vigente. Ningún cambio del contenido de pc1,
pc2, la salud ordinaria, el panel o los archivos de estado. En el nuevo
mensaje, channel_floor y starts se excluyen. Observar únicamente los
contadores acumulados del último bloque completo dentro de la ventana
de seis horas de PC2. Los permisos y el borrado de la revisión siguen
vigentes. No se crea un mecanismo de almacenamiento adicional.

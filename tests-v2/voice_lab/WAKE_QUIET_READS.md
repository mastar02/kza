# WE4-R · Lectura del único intervalo acústico que pasó WE4-W

## Diagnóstico condicional del 17 de diciembre de 2026 UTC

[WE4-W](WAKE_QUIET_PROBE.md) se aplicó al inventario completo de
[BA15](ADDRESSED_CONTROLS.md) en la revisión
`708e687b4e5bae7a8237d49cefb1840f8aaa7a90`. En 17 de
1.152 ondas se observó un cruce secundario sin detección ordinaria.
Una sola ventana superó las condiciones. Es un apagado literal sintético
de 3,20 s de recorte. El intervalo en cuadros es [25,65) con decisión
prevista en 49. Ya se conoce esta geometría al fijar el diagnóstico.
Ninguna transcripción decide el intervalo a consultar.

Comprobar si la lectura neutral de Turbo y el verificador Parakeet de
escritorio podrían siquiera acordar el nombre y el verbo. Hacerlo antes
de considerar otra implementación de captura. Congelar todo el banco,
su reloj y los 17 dictámenes. Rechazar una diferencia de población o
ventana. Preparar la entrada de `synthetic_parakeet` incluyendo los dos
márgenes de 320 ms de silencio del verificador secundario. Comprobar la
huella de la señal completa, la del intervalo sin márgenes y la de los
float32 que recibe el verificador. Usar sus pesos de TD1 y la biblioteca
de ejecución original.

Para Turbo usar los pesos, límites de GPU y lector de
[BA15-T](ADDRESSED_READS.md). La lectura con 320 ms previos es sólo
informativa. Hacer dos lecturas con carga independiente de cada motor.
Cotejar tokens normalizados, acierto del nombre inicial, verbo, objeto,
texto exacto, errores por palabra y umbrales de confianza del lector
principal. Una discrepancia, un error del nombre o del contenido, o la
falta de confianza bastan para descartar la hipótesis de que este cambio
de captura, por sí solo, recupere el resultado literal en esta prueba.

No se simulan sellos de continuidad, permisos, arbitraje, estado de la
casa ni una ejecución. Un acuerdo no implica admisión ni habilita despliegue.
Sólo se usa audio artificial con los sellos de BA15. La señal temporal
para el ejecutable de Parakeet permanece fuera de Git en el laboratorio.

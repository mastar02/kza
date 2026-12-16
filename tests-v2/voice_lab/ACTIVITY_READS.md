# AC5 · Cuándo una mejora de VAD recupera realmente palabras

**Estado** `proposed` · 16 de diciembre de 2026 UTC.

En 2.5.46 varios tramos alcanzaron tres cuadros con VAD positivo sólo
después de ajustar la señal. Falta saber si eso mejora la lectura.
Se conocen resultados de otros bancos y de la variante neutra de estos
bancos. Este contraste descriptivo no es una reserva de generalización.
Definido después de contar los recortes y antes de aplicar los perfiles.

## Mismas tomas, dos niveles y tres perfiles

Consumir `spanish_adapter_inputs.evaluation` de `0e0bd5ef`. Verificar el
metadato completo `26844022db221b6117a5e90b1dbc753da833e05d145ea57bedceee799d05628f`.
Conservar las 1.144 ondas y cada publicación de ambos brazos. Hay 975
recortes distintos por índice, huella de la lista ordenada
`84a1ec74fbd54dc16b3c84d1e64dbc38daf4e122ea17c5a55fa6afebff519ccd`.
KS2 tiene 79 y 141 publicaciones, 164 índices distintos, LQ1 113 y
186, 213 distintos, MA1 337 y 510, 598 distintos. Cada publicación
de 29 a 74 cuadros. Excluir los índices de onda completa. Ninguna
lectura contiene voz de la casa.

Para cada índice generar dos versiones PCM16 a 16 kHz. `native` es
la señal original. `quiet` divide cada muestra entera por 16 antes de
redondear a entero con empates al par, una atenuación ideal de 24,08 dB
también para el ruido previo. No equivale a distancia, ruido añadido,
pérdida de muestras o al AGC de la matriz.

Para cada nivel conservar `neutral`. Preparar `peak` y `hp100` con
`signal_views.transform`, como en los ensayos privados. Medir en
cada señal los cuatro contadores de `TrialVoice` con estado inicial
nuevo, cortes de 80 ms y Silero local en CPU. Usar la primera lectura
de Turbo con los parámetros de MA1-R, FP16 y GPU 0, sin añadir
pistas ni modificar la duración. Exigir coincidencia literal de cada
`native.neutral` con la lectura histórica de cada ocurrencia. Repetir
las 5.850 mediciones y lecturas en orden inverso. Comparar señal,
actividad y texto. Registrar por separado latencias del detector y del
decodificador, memoria, temperatura y consumo de proceso.

Exigir integridad de los ficheros, de los modelos y de la proyección
antes de publicar el informe. Sin reintentos selectivos. Admitir cortes
operativos por presupuesto de GPU, conservar sólo informes completos.
Sólo mediciones y agregados sintéticos fuera del repositorio. Sin
transferencia a la instalación ni reproducción.

## Selección antes de abrir las lecturas

Una sola regla candidata por nivel. Mantener `neutral` si tiene al menos
tres cuadros con VAD positivo, no necesariamente contiguos. En otro caso
considerar sólo ajustes con al menos tres positivos y una racha fuerte
de tres o más cuadros. Preferir mayor racha fuerte, luego más cuadros
fuertes, luego más positivos. Si persiste el empate preferir `peak`.
Si ninguno cumple, conservar `neutral`. No consultar la referencia, la
lectura, la voz, el resultado de la casa ni el brazo para elegir. Una
racha fuerte requiere VAD de 0,50 o más y RMS de al menos 0,006.

## Contraste y descarte

Por nivel, banco y brazo, informar el número de pedidos y controles,
sin entrega, parciales y publicados. Los resultados acústicos son
condicionales a la publicación. Mantener una observación por entrega
en cada brazo incluso cuando se reutiliza la señal. Comparar por separado
`peak`, `hp100` y la selección contra `neutral` del mismo nivel.
Desglosar publicaciones completas y parciales. Contar la frecuencia de
la selección, ganancia y pérdida de tres positivos y la diferencia de
errores de palabra, nombre literal inicial y coincidencia de palabras.
Distinguir el apagado literal, controles con nombre y verbo sin negación,
pérdidas de negación, inversiones y texto de apagado en un control.
Desglosar corrección, empate y deterioro en errores de palabra **entre
los que cruzaron hacia arriba el límite de tres positivos**. Mostrar
también ganancias y pérdidas de lectura exacta, incluso si se compensan.
No convertir actividad, acuerdo o contraste en permiso.

La selección queda descartada para promoción ante cualquier pérdida de
pedido exacto o de nombre, nueva exposición de control, nueva pérdida de
negación u oposición, mayor error total de palabras por banco y brazo
en pedidos completos, o falta de alguna mejora en apagados literales
completos en el nivel bajo. Una ganancia exclusiva en material atenuado
no justifica aplicar ganancia en vivo. Cualquier resultado favorable
exigiría otro banco sin usar, contrastar el recorrido doméstico con
dobles y comprobar latencia, estabilidad y privacidad.

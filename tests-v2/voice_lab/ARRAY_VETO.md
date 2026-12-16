# PR4 · Objeción de un micrófono sin activación

## Hipótesis propuesta el 16 de diciembre de 2026 UTC

En el ensayo PR3, elegir un único recorte secundario todavía deja competir
solo a los detectores que cruzaron el umbral. Un segundo micrófono puede
tener más evidencia de voz aun cuando su detector no identifique el nombre.
Esa observación sólo podrá quitar certeza sobre la sala. No podrá proponer
otra, abrir una ventana, recuperar una orden ni autorizar una acción.

El candidato se seleccionará sólo mediante constructor de laboratorio con
`voice-lab`. Mantendrá la elección PR3. Se compararán cuatro historiales
acotados de nivel y actividad de voz sin muestras de audio ni texto. Para
cada disparo se alineará la trama más próxima de cada sala por llegada a
la cola, con tolerancia de 120 ms, tomando hasta 15 tramas previas y tres
posteriores. Se requiere actividad de al menos 0,50 y nivel de al menos
1,8 veces el fondo durante tres tramas seguidas. Se compara el mejor mínimo
de esas ternas. La sala seleccionada debe superar a las demás en potencia
por un factor de dos tanto en amplitud normalizada como en la comparación
de niveles sin normalizar. Una muestra aislada, otra intervención distante
o el audio descartado de reproducción no aportan voz sostenida.

Sin evidencia suficiente se marca ambigua una primaria que ganó, retirando
su carácter solitario y la continuación local. Se retiene una secundaria
dudosa sin entregarla. Se cuenta la posible pérdida de una orden útil. No
se cambia el contenido del recorte, su tipo ni el permiso del verificador.

## Comparación prevista

Repetir dos veces los 24 casos, dos órdenes y tres brazos de
[PR2](ARRAY_VERIFIED.md). Confrontar con PR3 sobre los mismos PCM y las
mismas aperturas. Informar por separado errores claros, pérdidas de aciertos,
cambios de atribución, ambigüedades nuevas, duplicados, controles y efecto
del orden. Una disminución de errores obtenida omitiendo todos los pedidos
sería inútil. Exigir cero duplicados, cero nuevos errores de atribución,
cero pérdidas de aciertos y ninguna elevación de privilegios. Un control
aceptado por el verificador simulado mantiene bloqueada la promoción.
Los dos órdenes de entrega no representan nuevas frases independientes.

El tiempo de pared está acelerado. Los niveles, la actividad, el disparo y
el verificador están programados. No hay medición de proximidad con
hablantes reales ni inferencia de intención o ejecución en este banco.

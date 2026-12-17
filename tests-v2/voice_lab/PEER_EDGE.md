# HF16 · Ventanas mixtas en la medición privada de voz

**Propuesta de laboratorio** · 17 de diciembre de 2026 UTC.

En [HF15](PEER_MIXED.md) las ventanas `edge` conservaron los aciertos
observados y aportaron 9255 coincidencias en posiciones de pedidos
íntegros. La alternativa `joint` perdió seis en marcas parciales. Ninguna
de estas simulaciones mide la sensibilidad en casa ni la ejecución.

## Reglas de selección

Usar las dos bandas de [HF10](SOFT_VOICE.md), con el mismo calentamiento,
permiso, canal, generación y vigencia. Preservar las tres series de
ventanas existentes. Sólo si se observa una transición de piso a tenue o
de tenue a piso, evaluar también los **25 cuadros anteriores** cuando
todos sean válidos, de ambas bandas, y todavía no se hayan consumido.
El cuadro de la transición comienza su propia racha. No forma parte de
la ventana cerrada. No cerrar una ventana con un hueco, el final de la
captura, el vencimiento o una revocación.

Ninguna pareja se gasta dos veces, incluso si el lector está ocupado
o el audio no puede descifrarse. La clave y el anillo cifrado de HF10
son los únicos que permiten obtener el otro canal. No guardar nuevas
muestras. Mantener un único lector sin cola, con un máximo de 500 ms
para la evaluación, incluido el acceso al anillo. Descartar el resultado
si no se puede demostrar que la lectura sigue autorizada.

## Contrato de lectura

Sólo la vista `hf16` del socket privado, en las mismas condiciones que
HF12, incluye el campo 13 de `PrivateChannelFloor`, `mixed_voice`.
Exigir la vista HF12 completa y la presencia del mensaje adicional
incluso con cero oportunidades. El modo exclusivo `private-mixed-voice`
de `watch_audio.py` agrega `mixed_opportunities`, `mixed_assessed` y
`mixed_speech_like`. Un trabajador que no responde no da una negativa.
Las otras proyecciones conservan exactamente sus campos anteriores.
El estado público y el panel nunca reciben estos recuentos.

Sean F y S los cuadros de piso y tenues. Restar a F veinticinco veces
la suma de oportunidades tempranas y sostenidas. Restar a S veinticinco
veces las oportunidades de voz tenue. Ambos restos deben ser no
negativos. Las oportunidades mixtas no pueden superar ninguno de esos
restos, ni la suma de los dos dividida por 25 y redondeada hacia abajo.
Las evaluaciones no superan las oportunidades y las detecciones no
superan las evaluaciones. Estos son límites necesarios. No reconstruyen
el orden de llegada ni las posiciones de la voz.

Verificar la selección cuadro a cuadro contra el calendario sintético,
incluidos huecos y rechazos. Ensayar el primer y último cuadro del bloque
privado, cambios de consentimiento, ocupación, tiempos, ausencia del modelo
y canales intercambiados. Medir el coste con y sin revisión. Ninguna
medición permite transcribir, cambiar de canal, detectar un pedido,
actuar o alterar la configuración de la casa.

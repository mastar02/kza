# HX875 · ¿Distingue la sonda temporal una invocación de un nombre parecido?

Plan del 23 de diciembre de 2026 UTC. Sólo registros sintéticos de
[BA15](ADDRESSED_CONTROLS.md), ya usados en otros ensayos. El rótulo
histórico `blind` no convierte el banco en validación independiente.
No se abre audio real, se comunica con la casa ni se ejecutan acciones.

## Hipótesis fijada antes de calcular los márgenes en BA15

En el ajuste de BA1 el pulso de [HX856](TEMPORAL_ENDPOINT.md) sumó 37
primeras capturas completas y tres prohibiciones. Sigue vetado. En otra
colección, comparar el primer aviso de [KS840](SSL_TEMPORAL.md) con
el primer cruce de P12 y medir cuánto depende de una pausa, del ruido de
fondo, de la voz y de la redacción del apagado. La palabra inicial es
pertinente en un pedido y en su negación. Sólo en el primero correspondería
evaluar la orden. La sonda acústica aislada no decide ese permiso.

* Congelar las 2.916 ondas de ajuste, las nueve particiones, los pesos,
  la normalización y el margen principal de KS840. Reconstruir el ajuste
  dos veces en procesos nuevos en CPU. Exigir antes de puntuar BA15 la
  huella `182ed8bf0e157e5f4d770db0490525fe2e057a77c8260bb3a824f7c44d890d01`
  del informe de ajuste, incluida la identidad de los parámetros finales.
  Rechazar coincidencias del PCM con el entrenamiento, también con el
  relleno de cuadro. No descartar voces, pausas ni pedidos sin ventana.
* Verificar las dos copias del manifiesto
  `44f21b682cc3f2bfa4d59a0a6354276092737caab9b622905e32c32f369e5dcf`,
  el PCM de las 1.152 ondas y la caché
  `ff3e79cdf014ed208e81896783df4c7ebf6ea6348c5d4f80a8b106b095084167`.
  P12 se mide sobre la sonda, sin mezclar el detector principal ni el
  banco de ritmos. Usar el primer valor mayor o igual que 0,90 en f32,
  en cuadros consumidos de 80 ms. Verificar los resultados anteriores
  con los lectores de BA15. Mantener aparte si el dispositivo simulado
  publicó un clip por la vía habitual.
* Usar en frío el primer cuadro de Silero f, con base cero. El cálculo
  recibe desde f−3 hasta f+12 inclusive y sólo el relleno izquierdo de
  KS840. Si no se completa la ventana, no hay aviso. El brazo temporal usa
  la misma desigualdad estricta sobre el margen y avisa en f+14 cuadros
  consumidos, concediendo 80 ms de cálculo. No fijar un segundo corte.
  Conservar los tiempos observados aunque superen ese presupuesto.

## Cómo interpretar el resultado

Cada onda cuenta una vez. Registrar por separado P12, temporal y el primer
aviso entre ambos. Un aviso es oportuno si su fin de cuadro está después
del inicio y antes o en el final anotado de la frase. Registrar además el
aviso en cualquier momento, aun en el silencio, las ganancias, las pérdidas
y los adelantos frente a P12. Distinguir pedidos, apagados de luz, el
literal de apagado (clave 0), cada clase de control, cada perfil y cada
voz sintética. Dentro de cada grupo medir también el subconjunto sin clip
ordinario. Invertir el orden de ondas en el segundo proceso. Comparar por
identidad los márgenes y decisiones y documentar latencias, CPU y memoria.

Un cruce todavía no demuestra una publicación ni una transcripción. Para
justificar otro ensayo de transferencia se requiere ganar en pedidos y en
el literal de apagado sin perder avisos oportunos ni añadir o adelantar
avisos en controles. Cualquier aviso temporal en mención, nombre
confundible u omisión, o un p95 por encima del presupuesto, impide
recomendar la sonda como reemplazo. Se conservan todos los vetos de
KS840 y HX856. Ningún resultado habilita producción.

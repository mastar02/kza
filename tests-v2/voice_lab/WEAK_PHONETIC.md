# NV684 · P12 débil y confirmación fonética en el primer intervalo

Hipótesis del 22 de diciembre. Un máximo inferior al umbral de P12 pero
dentro de la primera isla de voz podría recuperar pedidos. La coincidencia
fonética podría excluir parte de los controles. Evaluación sintética sin
permisos ni salida al hogar. No se entrena con el banco ni se ajusta un umbral.

## Entradas y primera oportunidad

Usar FJ1 de [WK266-A](SEGMENTAL_BA1.md) y sus relojes, grupos y vetos.
Son 1.204 ondas BA1. Verificar primero los 156.963 cuadros de FT58-W,
con huella de los cuatro puntajes y nombres de caso
`0f3c9cdbaf5e2b0af8cb40c7ed31b1dcd8da820b42052bbfb783c3815d8204e4`.
Comparar la primera detección de P12 de cada onda a 0,90 con la calculada
sobre el audio original por el lector de referencia de WK266-A. Ante deriva
informar por separado y repetir la medida con los puntajes de la referencia
calculados desde cero. No mezclar bases ni sustituir los primeros cruces.

Definir f desde cero como el primer cuadro de 80 ms que contiene el cierre de
un bloque Silero de 512 muestras con puntaje al menos 0,35. Usar la ventana
WN4 de f−3 a f+15 inclusive, con ceros a la izquierda si falta inicio. Sin
un cuadro f+15 completo no hay opción adicional. Contar 11 puntajes P12
nulos antes de la primera ventana de 12 cuadros. Exigir al menos un puntaje
de 0,55 en la parte real de la ventana y ninguno de 0,90 desde el inicio
hasta su fin, con límites inclusivos en f32. El límite inferior viene de
[REARM](REARM.md) y es una hipótesis, sin calibración en KZA.
No usar puntajes futuros para decidir si abrir la ventana.

## Cota y motivos para terminar

Primero, suponer que un verificador ideal reconoce la ventana sin demora.
Expresar el cierre en base uno, sumar la demora en cuadros redondeada hacia
arriba y descartar la propuesta si supera la onda. Conservar el cruce
ordinario P12 si llega antes. Las etiquetas sólo sirven para puntuar.

Para cada pedido sin cruce oportuno, contar como recuperable el cierre
oportuno de la propuesta que preceda al primer cruce normal, si existe.
Esta cota permite suprimir todos los aportes dañinos, por lo que ningún
veto por exposición de la propuesta cruda basta por sí solo para detener
el ensayo. En cambio, terminar sin ejecutar el verificador si no hay
ganancia oportuna posible en F02, en los pedidos de reserva o en los
apagados de alguna partición que los contenga. Informar también cuántos
controles quedarían expuestos antes de verificar. Congelar las mediciones
en ambos órdenes y exigir identidad por posición, incluida la ventana.

## Verificador condicional

Sólo si pasa la cota, probar una vez por ventana admitida el motor IPA
de [BA3-C](P12_PHONETIC.md) con dos hilos y su regla fija
`Rule(0.025, 8, 0.25)`. Recortar los 19 cuadros originales S16LE.
Nunca reutilizar posteriores de onda completa. Medir la demora real de
la consulta en CPU y respetar su instante de disponibilidad. Validar
además [HF2 y WN4](SEGMENTAL_GRID.md), sin iteración por etiqueta.
Vetar cambios entre órdenes, nuevas exposiciones o adelantos en controles,
pérdidas, nuevos cruces prematuros o tardíos y cualquier incumplimiento de
WK266-A o WK264-E para la unión. Conservar ambos informes aunque sólo uno
falle. Aun con mejora acústica, no se autoriza promoción ni se infiere
ejecución de órdenes. Son bancos ya estudiados sin validación independiente.

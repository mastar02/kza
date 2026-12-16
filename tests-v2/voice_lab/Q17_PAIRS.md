# Q17-P · Acuerdo independiente sobre el apagado

**Estado** `proposed` · 16 de diciembre de 2026 UTC. Definido mientras
corren las dos pasadas de Q17 y antes de consultar sus textos o métricas.
No cambiar el lector ni el informe Q17. Sin inferencia, sin perfiles de
hablantes y sin ejecutar órdenes. Sólo usar los 504 ejemplos sintéticos
de KS2 y LQ1, incluidos los 252 controles, con el calendario de [Q17](Q17.md).

## Pregunta

¿Cuántas veces se obtiene evidencia concordante del apagado local si
dos lectores de familias distintas reconocen por separado «Nexa,
apagá la luz» en **el mismo intervalo**? ¿Cuántas veces ese acuerdo
aparece en controles o en órdenes cuyo destino o acción no es apagar
la luz local? ¿Cuánto podría recuperar un tercer lector en los casos en
que el primer par no coincide? No inferir confianza ni autorización.
El nombre en la onda completa y el verbo en un recorte no se suman.

## Registro

Para cada entrega contar el patrón de tres bits, en orden Turbo neutro,
sombra nativa de Parakeet y Qwen. El valor 1 exige que el texto completo
coincida con la expresión definida abajo. Contar también texto de sombra
vacío por separado. No dividir un voto entre publicaciones, invocaciones
o brazos. Si dos entregas de la misma onda dan positivo en una misma
combinación computar una sola onda y una marca de repetición.

Usar dos definiciones separadas y congeladas.

1. Coincidencia de palabras como en BA10 con `measure.words`, exactamente
   `nexa apaga la luz`. Incluye acentos o signos ambiguos.
2. Coincidencia conservadora sobre el texto completo en NFC, en minúsculas.
   Recortar y compactar sólo espacio ASCII. Aceptar exclusivamente
   `nexa`, opcionalmente seguido de coma o punto, un espacio, `apagá`
   o `apaga`, un espacio, `la luz` y opcionalmente punto final.
   No quitar comillas, interrogaciones, instrucciones, destinatarios,
   letras, saltos de línea, números ni ningún otro signo.

Reportar por cada banco y brazo, para ambas definiciones, las ondas
de cuatro estratos disjuntos. Son el pedido literal (par 0 de KS2,
6 de LQ1), los otros pedidos de apagado local (`expected=off`), las
demás solicitudes y los controles. Separar primera publicación aunque
esté incompleta, primera publicación íntegra si la **primera** está
íntegra y cualquier publicación. Mantener el denominador de ondas
aunque no haya publicación. En el último corte informar si hay
acuerdo en recorte parcial aunque también exista acuerdo íntegro.
Separar los positivos de cada lector, cada par, unanimidad y mayoría
de al menos dos. Dar las ganancias por mayoría respecto del par
Turbo y Parakeet, conservando los casos adversos. No contar otra vez
las ondas del orden inverso.

## Límites

Rechazar si hay ausencia de resultado, de EOS o diferencias de
estado, texto o tokens entre ambos órdenes. Una salida terminada en
EOS sin palabras cuenta como lectura sin evidencia. No excluir
controles con transcripción vacía. El análisis se permite aunque el
reemplazo directo se descarte por regresiones en Q17. Conservar los
vetos y no promover la regla. La concordancia de motores que
comparten una señal degradada no demuestra independencia de errores.
Ningún resultado pasa a Brain, Home Assistant, historial ni permisos.

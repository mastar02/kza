# CR187. Segunda lectura del mismo recorte en VD54

## Hipótesis y alcance

WLA1 y WLA2 recuperan nombres en pedidos sintéticos. En CS166 dos
controles con otro nombre conservan una propuesta incluso con acuerdo
entre el corte corto y el de pausa. Medir si otro decodificador sobre **los
mismos bytes** separa mejor esos casos. El contraste es exploratorio y
posterior a la observación de WT102 y CS166. No es una validación
independiente. Ningún resultado modifica la política de la casa.

## Protocolo previo al cruce

Fijar el comprobante WT102-U de VD54
`33755bc7517d026ed1077874c07d056311bb25fab6fb754aa542ce59bf3b8bae`,
el ejecutable inerte FT58 y las huellas de FT56-C de
`whisper_guard_audio.VD_READERS` en el mismo checkout de WT102-U. Revisar
el comprobante completo, las seis pasadas y los índices de cada lector.
Reconstruir las 240 posiciones de la primera mitad de FT56-C, incluidos
los huecos. Exigir el mismo caso, onda, intervalo, indicador de cierre y
contenido PCM de cada primer recorte original, corto y con pausa. El
preensayo CR186 fijó 198, 235 y 235 recortes respectivamente, con 668
claves distintas. El universo de lecturas FT56-C tiene 1580 claves por
pasada. Excluir sus ventanas acolchadas y segundas publicaciones.

Comparar por separado cada salida CT2 de base, WLA1 y WLA2 frente
a CTC español, RNNT, Q17, Cohere y Nano. Omitir Turbo como verificador
por compartir la base de CT2. Tampoco sumar votos de lectores como si
fueran independientes. Mantener los dos órdenes de reproducción aparte.
No elegir por referencia, sala o conocimiento de las etiquetas.

1. El segundo lector da una lectura completa de estado `ok` cuyo primer
   término normalizado es exactamente `nexa`.
2. Además del primer criterio, coinciden todos los términos normalizados
   en orden.
3. Como alternativa al segundo criterio, sobre el primero, comparar las
   dos propuestas tipadas del mismo FT58. Ambas deben estar dirigidas,
   aceptadas y ser específicas, con igualdad según `transfer_proposals.same`.

Conservar por posición sólo indicadores de la salida CT2 original que
cumple cada criterio. Sin reescritura de la lectura ni eliminación de
vetos. Publicar el total sin filtro al lado de cada grupo. Contabilizar
pedidos con nombre, valores y cobertura, transcripción exacta, controles
con propuestas, confusión con otro nombre, negación perdida, cortes
parciales y cierres VAD. Separar evaluación, F02, literal de apagado y
huecos de publicación nativa. Los grupos pueden solaparse.

Una caída en controles acompañada por pérdida de pedidos se informa con
ambos recuentos. Cero en pocos controles no prueba ausencia de riesgo.
El cierre VAD no acredita final de frase. No se mide la sala resuelta, el
despacho, la latencia en vivo ni un efecto. El procedimiento no usa red,
micrófonos, GPU ni Home Assistant. El informe contiene agregados y huellas,
sin texto ni audio.

## Reproducción

Trabajar con el entorno local de CS166 y el checkout de WT102-U en primer
lugar según `CT2_RESCUE.md`. Desde el checkout consumidor limpio, ejecutar
`python -BsuP -m cross_reader_run RAIZ_PRIVADA BINARIO_FT58` y repetir con
`--verify HUELLA` sobre el mismo directorio. Revisar la huella de
`cr187-comparison-vd54/summary.json` y los grupos de `panel.groups`.
No intercambiar directorios de entrada con un ensayo de otra versión.

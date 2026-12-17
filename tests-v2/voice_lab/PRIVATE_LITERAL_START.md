# WN10-H · Carga inicial dentro del plazo de revisión

Propuesta del 17 de diciembre de 2026, antes de medir la variante. El
[contraste WN10-D](PRIVATE_LITERAL_RPC.md) de b825171c conservó los cuatro
campos anteriores en el primer par, pero no completó la lectura adicional.
Su retorno nativo ocurrió a 910,86 ms, después de la respuesta. Los
primeros tres pares de la serie recibieron ocupado en ambos brazos, seis
llamadas en total. Los 25 restantes conservaron paridad. La observación
sintética está sellada por
`e558e257432ccd1ead5aede432bfeb7d66f27488b6bd680f66c034d46454f74c`.
La réplica directa sin RPC tardó 1.049 y 1.082 ms en frío y menos de 850 ms
en las otras 5.132 lecturas. La carga inicial requiere un margen propio.
No se infieren fallos del comando en vivo ni presión sostenida de la casa.

## Variación

Probar un máximo de 1.600 ms dentro del mismo límite compartido de 2.000 ms
del replay privado. Cubre la carga observada con margen para grabaciones
largas. El presupuesto restante después de la base y las dos velocidades,
el plazo del cliente, los 100 ms finales, la cancelación y el consentimiento
siguen mandando. Sin precarga, llamadas adicionales, espera artificial ni
segundo permiso. El ajuste se aplica sólo al último cómputo opcional
solicitado por REVIEW. Medir también las superaciones del tope histórico.
Conservar la latencia anterior del comando en vivo como observación
separada, sin extrapolar desde CPU a la GPU de producción.

## Contraste

Mismas 28 señales de WN10-D sin cambiar selección, orden ni clase. En dos
procesos independientes preceder la serie por el par AB de la primera
señal como en WN10-D. En un tercero preceder por el par AB de la más
larga, con desempate por primera posición. Mantener en los tres la misma
serie original alternando AB y BA. No recortar llamadas fallidas ni
reintentarlas. Preservar el mismo servidor, CPU, modelos y prueba de
paridad, ahora con tope nativo de 1.600 ms. Exigir los 29 pares de cada
proceso a tiempo, lecturas B completas, ninguna diferencia heredada y
ningún ocupado. Registrar los tres sellos y recalcular cada informe desde
sus observaciones. No conceder autoridad ni usar como evidencia de
calidad semántica, de caudal concurrente o generalización.

Ejecutar con el entorno de WN10-D y la misma CLI agregando
`--replica 1`, `--replica 2` o `--replica 3` tanto en la medición como
en la verificación. Los recibos son `wn10-rpc-h1.json`,
`wn10-rpc-h2.json` y `wn10-rpc-h3.json`. Para reproducir los 900 ms
usar el checkout original b825171c y el procedimiento WN10-D.

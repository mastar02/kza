# WK352 · ¿Cuántos apagados adicionales conservan la frase completa?

Propuesta de laboratorio del 22 de diciembre de 2026 UTC. Las cifras
aisladas de [WK314](LOST_READINGS.md) y los resultados condicionados
de [WK334](LOST_DELIVERY.md) ya se conocen. La presencia de Nexa y
de un verbo en dos lecturas también ocurre en muchos controles.
Queremos medir cuánto queda si ambas lecturas reconocen una fórmula
completa, antes de consultar cualquier referencia o resultado.

## Población

Usar las 1.204 ondas sintéticas de BA1, las dos pasadas de WK314 y la
interpretación PJ87 de [WK340](LOST_PROMPTS.md) en 2.5.81. Mantener los
vetos originales. Hay 131 cierres de P12, incluidos los 14 controles
cancelados. Las 117 entregas adicionales cuentan con las ocho columnas
SV1 y Turbo histórico sobre el mismo recorte, verificadas por WK314-A.
Esas lecturas son únicas aunque se use el mismo texto al comprobar
ambos recorridos. La columna adaptada de SV1 es un control de Cohere.
No contar modelos derivados entre sí como verificadores independientes.
El análisis no adquiere audio, no reentrena ni ejecuta servicios.

| Artefacto | SHA-256 |
| --- | --- |
| Inventario | `b540b71cbefbe22f759d4d869f2048821da049cfe9d43193386474afb16438f8` |
| Lecturas por sentido | `9d81d07cce0f3db27211308d0f63a728f1259a1d0568bad1290e71fd2be0dd0b` |
| Simulador WK334, 2.5.81 | `7c295ebc8f3c36d4c82b80d8009a456fc367118b90ffada94e108317c5a91b44` |
| Reproducción PJ87, WK345 | `4acf300cfd0749fb914079fc678f3ba9445d5d769e30611205eba5b76609bbfd` |

## Reglas

Sólo modelar una vía adicional cuando falte la ordinaria. No combinar
recortes, elegir un lector por entrada, cambiar permisos ni otorgar
autorización. Registrar también las propuestas en cierres cancelados,
sin atribuirles ningún éxito. Si falta testigo, contar la falta y
abstenerse. Mantener aparte 1.073 posiciones sin cierre y su motivo.

1. El lector de la simulación es por separado Turbo de WK314, WLA1
   o WLA2. Usar también cada uno solo como referencia de su cobertura.
   El contraste principal es **WLA1 con Cohere, acuerdo de palabras**.
   Declarar por separado cada combinación con las nueve columnas
   históricas, sin votación ni selección por rendimiento.
2. Cada lector exige el patrón de conmutación completo de VD54-W,
   con Nexa inicial, objeto y una sola dirección. Respetar sus citas.
   Para no borrar palabras imprevistas al normalizar, antes del patrón
   exigir caracteres del español en NFC, espacios, coma, punto y
   signos de interrogación y exclamación. No admitir dígitos, saltos
   de línea, símbolos intercalados, puntos suspensivos ni separadores
   incrustados entre letras de una palabra. El patrón sólo cubre
   encender y apagar luz o escritorio. No es una gramática general.
3. En la comparación por significado ambos lectores deben proponer
   exactamente la misma conmutación. En la comparación por palabras
   exigir además igualdad de toda la secuencia de measure.words.
   Sólo se usan los textos de las dos lecturas. No mirar clave de
   muestra, elegibilidad, referencia, etiquetas o efecto para decidir.
4. Contrastar las propuestas con las mismas filas de la casa simulada.
   La puntuación PJ87 se usa sólo al final. Acreditar una posición una
   vez, si se conserva la misma propuesta correcta en ambas pasadas,
   el cierre fue oportuno, hubo un acierto reproducible y no se perdió
   la frase. Reportar también la condición más estricta de texto exacto.
   No contar un efecto con cobertura insuficiente como éxito.

## Veto y límites

Contar consultas, acciones, F02, otros objetivos, causas de control,
partición y sentido. Vetar ante propuesta en control o destino o
dirección equivocados, pérdida de negación, efecto sin cobertura,
propuesta tardía o incompleta, contradicción, deriva, dependencia
del modelo conversacional, duplicado o confirmación falsa. Exigir
además al menos cinco aciertos adicionales de referencia y uno en F02
de referencia. Otra vía de ejecución o una nueva publicación en un
control invalidarían la comparación. Los 14 cancelados sin testigo
no son negativos verificados. Las decisiones de geometría y tiempo
son oráculos de evaluación. La simulación asume una entrega primaria
con silencio final y confianza favorable. No representa la latencia
integral, la independencia de los errores, los hogares ni las voces
naturales. Ningún resultado permite ascender esta vía a producción.

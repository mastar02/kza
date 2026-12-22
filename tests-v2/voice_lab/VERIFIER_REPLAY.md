# WT453 · ¿Qué pierde el verificador en los pedidos ya captados?

Propuesta del 22 de diciembre de 2026 UTC. Experimento sobre las 80
referencias y las 142 variantes **sintéticas y conocidas** de WT307.
Usar los datos de una habitación simulada y el perfil original con el
modelo conversacional en silencio. No usar grabaciones, controles en curso
ni una instalación real. El resultado sólo permite proponer otro ensayo.

## Hipótesis y alcance

Con WLA1 hubo 103 aciertos en 132 entregas. Hubo 15 denegaciones
atribuidas a la vía secundaria. Esa etiqueta puede reflejar desacuerdo,
una forma de hablar aún no cubierta o evidencia insuficiente. Sustituir
únicamente la lectura de Parakeet por una lectura independiente de la
familia Whisper podría recuperar pedidos sin perder otros. El contraste
de [WK366](SECONDARY_CONFIRM.md) medía aportes de P12 en otras posiciones.
Aquí se conserva cada publicación de la captura ordinaria de 2.5.81,
sin suponer el disparo ni tomar la decisión de P12.

Reabrir las 18 adquisiciones de [WT307](ADAPTED_CLOCK.md) con el lector
`ec117db73177247384b7e71f3ff71788559f9aac`. Verificar sus 14
comparaciones. Los tres inventarios de las comparaciones tienen estos
sellos SHA-256, en el orden referencias, variantes de ida y resto de
variantes.

- `d09f9190f9799c14db0965249dd6331d7e9ef87570f6ce8058e3158a6f752dc1`
- `3d4c20c1700061d97ca7dda41cb5288ac4fcd1426d4179373e402373b86752b3`
- `0bb953418dd8df4f96d7b10ccbc5dd2fda48a2164f6b25047e86a24bc0784090`

## Contraste cerrado

1. Identificar todas las publicaciones de comando por onda y orden.
   Exigir identidad del intervalo de la onda, tipo de activación y
   contenido acústico en las seis observaciones. Verificar integridad,
   historia del turno y límite de recepción con el protocolo de WT307.
   Conservar sin editar la primera lectura, sus índices y calidad,
   puntuaciones, sala, permisos, competencia, cortes, edad y estado final.
   Una segunda lectura no se puede inventar a partir del texto.
2. Comparar sólo tipo 5, el mismo audio de cada intervalo publicado.
   Leer con Cohere y Nano localmente en CPU, una vez en cada orden
   por motor, opciones de VD54-I. Conservar también textos vacíos, fallos
   y discrepancias. La referencia para cada lector de órdenes es su
   propio Parakeet original, incluido su texto vacío si lo hubiera.
   Cohere y Nano no cuentan como dos votos independientes.
3. Reproducir las nueve combinaciones y ambos órdenes con el simulador
   de entregas de [FT63](../../crates/nexa-brain/tests/voice_lab/echo63.rs),
   versión 2.5.81, contrato PJ87. No rellenar una cola desconocida ni
   inferir silencio. Usar el reloj observado del original en todas las
   comparaciones. Una observación omitida que se vuelva necesaria al
   cambiar de lector sigue faltando. La prueba aísla el cambio de texto,
   sin simular el retraso de la nueva inferencia. Registrar por separado
   latencia, CPU, discrepancias y la cota de 1.800 ms exclusiva.
4. Comparar el control reconstruido con las decisiones, efectos y
   aciertos de WT307. Mantener cada discrepancia como veto de paridad.
   Un pedido cuenta una sola vez y sólo recibe crédito emparejado si
   acierta en ambos sentidos. Registrar diferencias de texto y de
   resultado por separado. Informar F02 y F04 por cohorte, las demás
   órdenes, las 90 ausencias y el número de entregas primarias que esta
   vía no puede modificar. Nunca trasladar una ganancia de otra captura.

## Límites de avance

Exigir al menos un nuevo acierto de apagado local F02 y tres nuevos
aciertos totales en el mismo par sin perder ninguno. Bloquean también
una discrepancia de paridad o de inventario, una pérdida de cobertura,
una actuación con cola no resuelta, un efecto indebido, una confirmación
falsa, un duplicado, una decisión inestable o una lectura fuera de plazo.
No elegir la mejor pasada. Si la entrada no admite reconstrucción,
registrar el impedimento y mantener el veto. Sin validación posterior
con controles, reloj real, competencia entre salas y otras voces no se
considerará este contraste evidencia para habilitar otro motor.

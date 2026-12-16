# BA7-P · Cortesía y pedidos directos en la lectura previa

Protocolo propuesto el 16 de diciembre de 2026 sobre `86dc7dad`, antes
de programar y medir BA7. [BA6-D](BRIDGE_ATTRITION.md) ya examinó estas
mismas voces, fórmulas y pérdidas de [BA5-P](BRIDGE_FORMULAS.md). La
pregunta retrospectiva es cuántos aciertos de P12 conserva una regla
literal que incorpora formas del intérprete nativo. La primera reserva
ya fue observada. No se abre la reserva ciega ni se obtiene validación
independiente. Sólo se releen artefactos sintéticos locales.

## Regla única

Primero conservar exactamente cada resultado de `bridge_formulas.literal`.
Sólo para los descartes, aplicar una vez las siguientes reglas al texto
completo de Parakeet (`shadow`). Mantener «Nexa» inicial con coma opcional
y un espacio, tras ignorar mayúsculas y espacios ASCII repetidos o externos.
Exigir coincidencias literales completas. No restaurar un nombre, verbo,
negación, preposición, acento fuera de las variantes indicadas ni destino.

Para imperativos y deseos admitir un punto o una admiración final, signos
de admiración pareados o ninguna marca. Para hora y modal aceptar un punto
o interrogación final, «¿…?» o ninguna marca. Una apertura exige su cierre.
Rechazar comillas, peticiones interrogadas fuera de esas dos clases,
negaciones, condicionales, discursos referidos, correcciones, combinaciones
y toda otra puntuación. Una cortesía significa un único «por favor» o
«porfa» al inicio o al final del cuerpo, separado por espacio o coma
seguida de espacio, siempre dentro de la puntuación final.

- **Conmutación con cortesía**. Verbos y objetos completos de BA4 para
  `on` y `off`, incluidos plurales y destinos, o de BA5 para `room_on`
  y `room_off`. Exigir una cortesía. En el grupo de sala excluir cortesía
  inicial junto a un verbo terminado en «me» y la apertura «¡».
- **Deseo directo**. «Quiero que», «te pido que» o «necesito que» seguido
  de «prendas», «prendás», «enciendas», «encendas» o «encendás» (`on`),
  o «apagues» o «apagués» (`off`), y «la luz» o «las luces». Sólo en
  esta forma se admite una cortesía opcional en cualquiera de los extremos.
- **Modal**. «Podés», «podes», «puedes» o «podrías» con «apagar» (`off`),
  «prender» o «encender» (`on`), y «la luz» o «las luces». Sin destino,
  pronombre o cortesía.
- **Hora**. `time` para «qué hora es», «qué hora tenés», «qué hora
  tenemos» o «qué horas son», solos o precedidos por «decime», «dime»,
  «me decís», «me dices», «me podés decir», «me podrías decir»,
  «me puedes decir», «podés decirme», «podrías decirme» o «puedes decirme».
  Con uno de esos encabezamientos también se permite «la hora».
  Opcionalmente «ahora» y después una cortesía sólo terminal. Se admiten
  esas mismas palabras sin sus tildes.
- **Orden del color**. `yellow` para «poné», «pone», «poneme» o «pon»
  seguidos de «amarilla la luz» o «amarillas las luces». Sin cortesía,
  otro atributo ni destino añadido.

Las formas se basan en `multi_rate.rs`, `multi_rate/local_switch.rs`,
`multi_rate/direct_wish.rs`, `home/room_lighting.rs`, `split_light.rs`
y `nexa-nlu/src/grammar/light.rs`. Sólo se proyecta una condición textual
para descartar publicaciones nuevas. Se mantienen todas las exigencias
nativas de confianza, coincidencia, sala, vigencia, permisos y seguridad.
No se autorizan órdenes, se cambia el enrutamiento ni se repite inferencia.

## Población, cálculo y condiciones de descarte

1. Fijar las selecciones de BA4, BA5 y BA7 con las capturas de BA1 selladas
   antes de consultar etiquetas, Turbo, recibos o proyecciones previas.
   Aplicar el mismo selector a todos los aportes, sin elegir por ID, voz,
   sala, perfil, banco, éxito ni exposición. Verificar orden y firma de
   cada recorte, incluido cada descarte. Conservar la identidad de todos
   los aportes y la categoría de todo lo que ya admitía BA5.
2. Volver a validar los insumos de BA3-R. Reproducir BA5 completo y exigir
   igualdad byte a byte usando la procedencia original de
   `ba5p-rc43ba5p1.json` en `53b7cedfdf592a444ff1ec13a9a1c7c92c0221c8`,
   SHA-256 `946fb40e0e9d66fb68b7038091fdf158ed5c19e17e0d891480861fe3a78a8885`.
   Comparar las mismas 1.204 ondas, 312 publicaciones ordinarias y 117
   aportes nuevos de P12, con 35 acciones, 22 consultas y 60 controles.
   Los recibos provienen de Brain `79ec300a`.
3. Reutilizar `bridge_preflight_score.report` sin cambios. Conservar los
   informes completos BA5 y BA7. Mostrar diferencias en publicaciones,
   aciertos recuperados frente a BA5 y pérdidas frente a P12 por ID, banco
   y perfil `silent`, `turn_on` y `turn_off` sin sumar perfiles. Contar
   cada control publicado, aunque Brain lo haya rechazado. El descarte
   proyectado no borra las verificaciones internas ni la exposición
   observada, incluidas llamadas al modelo e intentos sin efecto.
4. Mantener los vetos de BA5 en cada banco y perfil. Impiden avanzar
   cualquier publicación nueva de control, interacción, riesgo BA2,
   discrepancia de categoría, pérdida de aciertos frente a P12 o falta
   de mejora frente a la vía ordinaria en ajuste o primera reserva.
   El criterio adicional de cero verificaciones internas nuevas de
   controles sigue incumplido. Una deriva de la vía ordinaria, identidad,
   orden, evidencia, procedencia o repetibilidad invalida el informe.
   Ningún resultado permite promover una versión ni reajustar la regla.

## Reproducción

Desde un checkout limpio, usar la raíz externa de laboratorio `$L` con
los artefactos sellados ya usados por BA6. Cada comando calcula dos veces
el informe y comprueba los bytes. El primero crea un archivo nuevo
`$L/ba7p-rc43ba7p1.json` sin sobrescribir. El segundo exige su SHA-256.

```sh
python -B tests-v2/voice_lab/bridge_courtesy.py "$L" ba7p-rc43ba7p1
python -B tests-v2/voice_lab/bridge_courtesy.py "$L" ba7p-rc43ba7p1 --verify "$PIN"
```

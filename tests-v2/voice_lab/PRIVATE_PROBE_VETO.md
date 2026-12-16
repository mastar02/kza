# PC5-V · Aislamiento de cruces de P12 antes de una captura

Prerregistro del 16 de diciembre de 2026 sobre `86dc7dad`. Ensayo con
cuadros inventados en un módulo exclusivo de `cfg(test)`. Ningún permiso
real, micrófono, modelo, registro, transporte, audio o acción participa.

## Hipótesis y unidad

PC2 agrupa primaria y P12. En [PC3](PROBE_LINKS.md) hubo grupos exclusivos
en 16 de 30 posiciones de apagado local, sin ganancia estricta verificable.
¿Se pueden separar cruces acústicos de ventanas sin competencia conocida
con memoria constante, antes de enviar nada? Medir grupos de P12 por
750 cuadros consecutivos medidos de 80 ms. Los 60 s son de señal nominal,
no de reloj de pared. No unir las 360 ondas cortas de PC3 para simularlos.

Se usa la vía de revisión de `crates/nexa-audiod/src` como referencia.

- `runtime.rs:2281-2325,2347-2403,2408-2468` y
  `hw/onnx/wake/private.rs:64-70` dan el bit P12 autorizado (≥ 0,90),
  el puntaje de primaria (≥ 0,40) y el máximo multirritmo de ese cuadro
  (≥ 0,55). Umbrales inclusivos en f32. El banco puede vetar aunque no
  llegue a tomar una grabación. Observar antes de cancelar o consumir.
- Simular ocupación si hay captura, reserva, provisional, decisión de
  banco pendiente o interrupción en curso. La voz reproducida, el eco y
  el seguimiento quedan fuera del dominio de revisión. Si impiden observar
  un cuadro se pierde continuidad. Una toma ambiental no es una orden.
- Exigir además un testigo de cola libre, ocupada o desconocida en cada
  cuadro, incluida la verificación en curso y la observación de cola
  posterior de una orden. La cola de envío puede vaciarse al recibir una
  orden (`runtime.rs:3117-3158`), antes de concluir la verificación.
  `delivered` indica una entrega previa y `command_tail.rs:202-255`
  conserva decisiones terminales. Ni la ausencia de recibo ni el espacio
  libre en el canal aseguran inactividad. El testigo completo es una
  **hipótesis sintética**. Sin él nunca se acredita aislamiento.

## Regla fijada antes de implementar

1. Un permiso lógico por fuente, época y generación. Sucesivas renovaciones
   válidas pueden compartir medición como en `paired/incomplete.rs:194-224`.
   Cada concesión dura menos de 2 s y debe seguir vigente al observar.
   Revocación, pausa, cambio de identidad o expiración en cualquiera de los
   relojes (incluido el horizonte de seis horas) invalidan todo el medidor.
   No puede volver a activarlo un resultado demorado. Se requiere otro
   medidor para un permiso nuevo.
2. Calentar durante 32 cuadros sin consultar P12. Un salto de posición,
   tramo o reloj rompe la continuidad. Un bit ausente tras el calentamiento
   o un puntaje ausente, no finito o fuera de rango invalida el bloque.
   Descartar el parcial, sin contarlo como cero. Exigir de nuevo 32 cuadros
   de contexto y 750 medidos. La pérdida se comprueba por ausencia de cierre.
3. Unir los cruces **de P12** hasta 12 cuadros seguidos sin P12. Mantener
   únicamente contadores y marcas de veto. La ventana comprende los 12
   cuadros previos al primer cruce, los cruces con sus intervalos y los
   12 posteriores al último, ambos extremos incluidos. Un veto en el
   último cuadro todavía cuenta. La primaria por sí sola no prolonga
   este grupo, a diferencia del agrupamiento de PC2.
4. Partición por grupo al cerrar el bloque. Primero, censura por falta de
   margen izquierdo, derecho o ambos. Después, veto demostrado antes del
   primer cruce, simultáneo o posterior, en ese orden. Dentro del margen
   anterior se prioriza primaria, banco, captura y cola. Desde el disparo
   manda el primer cuadro con veto, con el mismo desempate. Conservar los
   dos marginales de tiempo y causa. Sin veto demostrado, cualquier cola
   desconocida en la ventana obliga a abstenerse. El resto son aislados.
5. Distinguir como subconjunto el primer grupo aislado **solo** si es el
   primer cruce medido del permiso, en su primer bloque íntegro, sin veto,
   dato desconocido ni discontinuidad anterior tras calentar. Un cruce
   posterior puede estar aislado localmente aunque la oportunidad inicial
   esté agotada. Al cerrar se vacían grupos, márgenes y totales. No hay
   arrastre entre bloques ni una nueva oportunidad inicial por bloque.
   Los grupos que atraviesan un borde pueden dar dos fragmentos censurados
   y nunca dos créditos. No se conserva una secuencia de cuadros.

## Pruebas y criterio de descarte

Comparar PC2 y el prototipo sobre las mismas entradas generadas. Exigir
que un cruce sostenido dé un solo crédito, que se respeten los umbrales,
ambos órdenes y el desempate, que el último cuadro pueda vetar y que una
cola desconocida jamás produzca crédito. Comprobar pérdidas, rachas,
bordes, cierre exacto, expiración, cambio de permiso, reinicio y ausencia
de fugas. Descartar si hay crédito prematuro, discrepancia de conservación
o necesidad de guardar trazas. Ejecución focalizada desde la raíz con
`cargo test --locked -p nexa-audiod --lib paired::incomplete::coverage::private_probe_veto::`.

Ninguna categoría demuestra un pedido, texto, destino o ganancia.
`runtime/lab_probe.rs:76-168` puede vetar fuera de la ventana, exigir
prefijo, VAD, arbitraje, endpoint y una decisión posterior de silencio.
El calentamiento es inobservable y una pérdida posterior sigue siendo
posible. No se simula ese despacho. El contador no rearma la sonda,
no evita vetos y no concede permisos.

## Resultado sintético del 16 de diciembre

Prerregistro `31ba8aa7`. La misma serie inventada de 32 + 750 cuadros
dio seis grupos de P12 sola en el medidor PC2 existente. De esos seis,
PC5-V separó un veto anterior del banco, una captura simultánea y una
cola ocupada en el duodécimo cuadro posterior. Otra ventana carecía de
testigo de cola libre. Quedaron dos aisladas, una de ellas primera en el
tramo medido. Al omitir el testigo sin competencia conocida, el caso de
control quedó en abstención. Son ejemplos construidos para distinguir las
categorías. No estiman su frecuencia ni sustituyen los pares de PC3.

Pasaron nueve pruebas específicas y las 25 del módulo de cobertura en Mac
arm64 con Cargo sin red. Se probaron los cinco estados de veto o duda en
cada desplazamiento de −13 a +13 cuadros, la interrupción en el último
cuadro y una nueva concesión válida justo después de vencer la anterior.
El estado del prototipo tiene una cota estática de 256 bytes y conserva
solo el último testigo de renovación y continuidad, marcas y contadores.
Las pruebas no miden latencia o coste de sincronización con el verificador.

Es viable contar ventanas con vetos conocidos. La ruta observada carece
de un testigo integral de la cola. Haría falta demostrar su cobertura
antes de atribuir aislamiento en el servicio. Además, cualquier corte
descarta el bloque completo y puede sesgar la muestra hacia tramos
tranquilos. No hay una estimación de cobertura de la casa ni se propone
habilitar capturas.

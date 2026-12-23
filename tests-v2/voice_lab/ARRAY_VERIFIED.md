# PR2 · Competencia entre primaria y tempo en cuatro salas

Protocolo de laboratorio propuesto antes de correr sobre `5b813f5844b4ddba29ccc00ee25774dd6a77b432`.
No habilita acciones ni el despliegue de ninguna variante.

## Hipótesis y límites

En `crates/nexa-audiod/src/main.rs:184–246`, la lectura adicional exige un
verificador separado y se habilita por sala. En `runtime.rs:2814–2889` la
provisional carece de reclamo propio. La prueba de quietud de
`arbiter.rs:442–493` consulta la generación de los reclamos primarios.
Se espera que una primaria, aun lejana, impida o cancele una secundaria
coincidente. Se intenta refutar que dos secundarias sin primaria puedan
ambas llegar a publicación. Un doble envío al suscriptor cuenta como
duplicación acústica. Para evaluar una segunda acción haría falta Brain.

PR2 usa cuatro `RoomPipeline`, un árbitro predeterminado y un servicio de
audio simulado con un suscriptor ya conectado, sin seguimiento ni sondas.
La VAD, los scores del detector y el resultado del verificador son dobles
programados. Se ejecutan el remuestreo de `WakeBank`, los dos relojes de
tempo, los endpoints, la verificación compartida, la espera, los vetos y la
publicación reales. Las trazas anteriores `array_lab/measured.rs:108–118`
no tienen las dos trayectorias de tempo de cada sala. P12 queda excluido.
No se leen archivos de audio, textos, credenciales, modelos o datos domésticos.

## Diseño fijo

- Misma señal para cada combinación de caso y canal en los tres brazos
  `primary`, `desk` y `all`. El primero tiene solo la primaria. El segundo
  agrega tempo en escritorio. El último agrega tempo en las cuatro salas.
  Dos órdenes de servicio por cuadro, escritorio, living, cocina, hall y el
  inverso. Se conserva el orden observado de publicaciones. Invertir la
  llegada no genera otra frase independiente.
- 96 cuadros de 1280 muestras, 16 kHz mono. Índices desde cero. Voz simulada
  en [24,49), salvo silencio y el canal retrasado de la prueba tardía
  (12 cuadros más). Niveles 0,08 cerca, 0,025 lejos, 0,001 de fondo.
  Empates con dos salas a 0,08. Identidad de cuadro y sala codificada por
  signos conservando nivel. VAD binaria sobre el intervalo, sin deriva.
- Primaria 0,65 y umbral 0,40. Pico de tempo en el cuadro fuente 34,
  a partir del primer bloque producido ahí por cada razón 11/10 y 12/10.
  Máximo 0,84 salvo los controles del límite 0,55. Los demás scores son
  cero fuera del pulso. Se comprueba la trayectoria contra el reloj fuente
  y que las vistas opcionales nunca sustituyan al puntaje primario.
- La condición de voz larga y limpia debería permitir abrir la provisional
  en 42, tras ocho cuadros de espera. Una primaria del hall en 36, 42 o 45
  prueba respectivamente prioridad antes, en el límite y después de abrir.
  Un control en 60 espera evidencia de que el verificador recibió la toma
  de escritorio antes de permitir la primaria del hall. Esta última tiene
  voz demorada, un desfase de entrega simulado, sin inferir distancia física.
- Verificador común de uso exclusivo secundario. Cada llamada debe contener
  el PCM de un único intervalo íntegro, con 320 ms de ceros a cada lado.
  Devuelve texto sintético no vacío o vacío según el control, sin consultar
  ningún resultado de captura. Se exige concordancia con el PCM publicado
  sin relleno y ausencia de invocaciones para las primarias.
- El reloj de señal común se avanza con una barrera por canal y cuadro.
  Se exige drenaje del último cuadro, sin reinicios, y avance acelerado en
  menos de 1500 ms. El reloj de veto de 1,5 s sigue siendo de pared. Se
  espera la resolución de todos los seleccionados con la captura abierta.
  Las esperas observadas en el host no estiman latencia de uso doméstico.

## Casos y criterios

24 escenarios × 3 brazos × 2 órdenes. Se fijan primaria local, solo tempo
local o remoto, solo detección lejana, cuatro fases del veto remoto, veto
local, dos tempos con ambos sentidos de ventaja o empate, empate primario,
control ajeno aceptado y su gemelo rechazado, silencio con o sin primaria,
cuatro tempos, ambos lados de 0,55, voz sin cruce, cuatro primarias,
verificación mixta y dos tempos sin escritorio.

Por onda se informa sala esperada o empate/control, huellas de entradas,
cruces, aperturas en orden, primer envío y todos los posteriores con
intervalo, huella, titularidad, ambigüedad, recorte y espera. Se distinguen
el rechazo previo a abrir (sin atribuir causa interna), los descartes con
etapa y causa observadas, las cesiones y el silencio. Las salidas cuentan
pérdidas, nuevas exposiciones secundarias, controles, duplicados y destino
equivocado. No se escoge la mejor toma de varias. El primer envío determina
la comparación de sala. Para contar un acierto se exige además una sola
entrega, sala clara correcta, voz íntegra y ausencia de marca de corte.
Se separan empates y controles sin sala esperada.

Bloquean cualquier ampliación los duplicados, la publicación de controles,
los titulares claros erróneos, las pérdidas respecto de primaria o cambios
de ganador claro según el orden. Se informa el hallazgo aun cuando bloquee.
Se invalidan ejecuciones con huecos, cruces o PCM inconsistentes, causas de
descarte ausentes, controles de verificación sin cumplir, saldo pendiente
o tiempo excedido. La exposición con texto aceptado por el doble solo
demuestra que la captura puede llegar a Brain. Ni la frecuencia ni la
precisión reales se estiman con esta matriz.

## Reproducción

Desde el árbol de la prueba, sin modelos ni dispositivos físicos.

```sh
cargo test --locked --offline -p nexa-audiod --features voice-lab --test array_lab verified::
cargo test --locked --offline -p nexa-audiod --features voice-lab --test array_lab -- --ignored --exact verified::synthetic_array_verified --nocapture
```

Conservar solo ejecuciones con estado cero y un cierre de matriz completo.
Cada línea propia empieza con `PR2 ` seguida de JSON. Las duraciones medidas
y el primer receptor simultáneo deben contrastarse aparte de los conjuntos
de titulares, aperturas y descartes.

## Apéndice de auditoría después de la primera pasada

Se conservan los casos, los criterios y las definiciones de la primera
medición de `3346daf7`. La comparación se hace por caso, brazo y orden.

- `order_changes` conserva el cambio de sala clara de la primera entrega
  al invertir el orden de servicio. Una entrega ambigua y una ausencia
  carecen de sala clara. `first_order_changes` compara la sala del primer
  envío aun si es ambiguo, incluida la transición entre envío y ausencia.
  Cada par suma como máximo una vez, solo en la fila inversa. Un cambio
  entre dos empates ambiguos solo afecta el indicador nuevo.
- `wrong_clear` sigue contando el primer envío claro de sala incorrecta,
  incluida una elección clara ante empate. Los controles se contabilizan
  por exposición y una entrega ambigua no suma como error claro.
  `wrong_inherited` cuenta la misma primera sala clara equivocada que
  `primary` en esa cronología, incluso en la propia referencia.
  `wrong_new_primary` y `wrong_new_secondary` reparten los otros errores
  según el tipo real del primer envío. La suma de las tres partes debe
  coincidir con el total. `first_secondary` permite ver si ese primer envío
  es de tempo, independientemente de cuántos lleguen después.
- La lectura de contadores y el observador de trazas usan bloqueos
  distintos. En el ejecutor de un hilo el incremento y el registro de
  descarte se realizan sin suspensión intermedia. La primera pasada no
  demuestra una carrera. Durante la espera cualquier discrepancia mantiene
  la sala pendiente. Se conserva el límite de 1850 ms. Al terminar las
  tareas se vuelve a exigir la igualdad de la instantánea y la traza final.

## Prueba de entrega única a partir de 6ce60efa7

La medición original de PR2 precede al veto de entregas secundarias solapadas
entre salas. Para reproducir esa medición se conserva su revisión original.
La matriz actual mantiene las mismas 24 señales, los tres brazos y los dos
órdenes de servicio. El criterio de validación distingue dos situaciones.

- En el ensayo con primaria tardía, la señal debe abrir una primaria después
  del último cuadro verificado y antes del descarte. Se exige la marca de
  descarte previa a la publicación y que no se entregue la secundaria.
- En PR2 sin primaria, todas las aperturas de tempo ocurren en el cuadro 42.
  Si se invalida una verificación positiva, debe existir una única entrega
  de otra sala en el mismo episodio. Ambas aperturas deben preceder al
  descarte y quedar dentro de sus tomas. La entrega se compara muestra a
  muestra con la entrada verificada sin relleno. No se fija cuál debe ganar.
  En PR3 y PR4 la cesión experimental sigue teniendo una causa distinta.

La etiqueta `quiet_proof_invalid` por sí sola no identifica al competidor.
Los registros de apertura y entrega comprueban que el veto es compatible
con la competencia entre salas. Incluso en esta simulación una invalidación
interna por otra causa puede emitir la misma etiqueta. La prueba no permite
atribuir un descarte de la casa ni medir su frecuencia. La prueba
`two_verified_rooms_share_one_delivery_in_either_service_order` ejecuta
el par de escritorio y hall con ambos órdenes al activar `voice-lab`, sin
necesidad de solicitar la matriz completa.

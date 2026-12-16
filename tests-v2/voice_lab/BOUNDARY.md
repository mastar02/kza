# EA1 y EA2 · Voz que reaparece justo al cerrar el pedido

## Propuesta previa del 16 de diciembre de 2026 UTC

En 2.5.37 el final por nivel puede coincidir con un reinicio de voz
que tiene VAD alto pero aún no alcanza el umbral RMS. Una diferencia
de un paso S16 altera el recorte de un ejemplo artificial. En el caso
mínimo de 160 ms no se detecta la continuidad porque se observan los
pares a partir del primer cuadro **siguiente** al de cierre. El primer
cuadro queda de un lado y el segundo del otro. Reproducir la prueba
`resumed_vad` en `523a714862827333dad3647642b55cd9ee7707f4` con
`cargo test -p nexa-audiod --test room_pipeline --features voice-lab -- resumed_vad --nocapture`.
La VAD inyectada y el nivel constante aíslan el límite sin representar
un micrófono ni reconocer palabras.

## Comparación

* A representa la captura y los 24 cuadros de observación de 2.5.37.
* B conserva un bit del último cuadro de la misma sala, proceso y
  continuidad, exclusivamente para vetar si la primera trama posterior
  lo confirma. Se usan los mismos dos mínimos inclusivos de la cola,
  VAD 0,35 y RMS 0,002. Excluir reproducción enmascarada y evidencia
  inválida. B debe mantener los 24 cuadros posteriores, vencimientos y
  el PCM exacto. Solo puede cambiar silencio o incertidumbre por
  continuación. Un hueco o reapertura borra ese bit.
* C prueba además posponer el cierre por nivel si reaparece VAD de al
  menos 0,50 con RMS de al menos 0,002 tras tres o más cuadros completos
  consecutivos por debajo de **ambos** umbrales de la cola. Se permite
  completar la nueva evidencia de VAD sin depender del umbral de
  liberación del AGC. Mantener el límite duro y el veto B. No inventar
  una activación ni postergar escuchas sin habla. Contrastar arrastre de
  VAD continuo, pulsos aislados, otra frase y regreso tenue. Esta
  variante puede reunir voces independientes y alterar decisiones.
  Conservarla como hipótesis hasta demostrar beneficio y seguridad.

EA1 usa controles unitarios y el recorrido real de `RoomPipeline` con
muestras y probabilidades conocidas. En EA2 comparar la misma serie
Silero sobre cada una de 1.296 ondas sintéticas de cuatro voces. Aislar
el cierre inyectando un solo cruce a 0,95 en el primer cuadro cuyo extremo
alcance 400 ms desde el inicio directo. El brazo sin cruce exige cero
entregas. No medir detección del nombre con ese pulso. Separar cada
perfil y pausa, pedidos de apagado local, controles y correcciones de
último momento. Medir la primera entrega que conserva ambas partes y
permite silencio posterior, las partes perdidas y las exposiciones
nuevas por pareja. Invertir el orden de las variantes o repetir sus
huellas antes de usar los resultados.

Comprobar también la captura en los 1.204 WAV de ajuste, guardia y
contraste con la referencia y H90. Usar las mismas series selladas de
detección y actividad. Una diferencia en un control, en el momento de
cierre o en el PCM requiere seguir ese recorte hasta su decisión simulada
antes de proponer una promoción. Vetar C ante una pérdida, una exposición
insegura o ausencia de mejora demostrada fuera de la reproducción
mínima. B se juzga por la eliminación de la ventana de silencio espurio,
incluso si C no se conserva. No cambiar umbrales de activación, permisos,
selección de sala ni criterios de ejecución. Ningún ensayo habla o actúa.

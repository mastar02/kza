# LP3 · Advertencia de inicio perdido tras NoSpeech

## Propuesta experimental previa a la prueba, 16 de diciembre de 2026

Base `878518ed63e4660548a146315663c5cded5ae8fb`. En el barrido sintético de
[LP2](QUIET_PRESSURE.md) 8/44 cruces propios bajo presión perdieron 80 o
160 ms del inicio sin advertencia. Otras 16/44 publicaciones correspondían
al disparo previo. No hubo entregas dobles. LP3 sólo trata el primer caso.
El pulso 0,99 es un estrés de laboratorio. Estas proporciones no miden la
casa ni la comprensión de palabras.

### Por qué se descarta agregar muestras

En la base, `crates/nexa-audiod/src/arbiter.rs` (477–492, 605–658)
registra actividad al retirar un reclamo, incluso si se rechazó. Durante
1,5 segundos la prueba de inactividad no distingue ese antecedente de otra
sala retirada. Una interrupción de otro hablante también puede ser contigua.
Ni la continuidad del transporte ni la energía prueban una sola intervención.
Recuperar muestras cambiaría la entrada de los dos reconocedores, el
límite temporal de revisión y posiblemente la interpretación de una cita.
Se descarta conservar PCM de la toma rechazada o alimentar con él cualquier
activación, verificación o elección. Se estudia únicamente un veto adicional
para una entrega que ya ganó. Brain ya trata `leading_speech_cut` como
motivo de silencio en `src/pipeline/dispatch.rs` (917–923).

### Regla congelada

1. Por sala y sesión observar un disparo primario de fondo sin voz en sus
   15 cuadros previos retenidos. Fondo exige VAD en [0, 0,20) y RMS positivo
   hasta 0,004 inclusive. Los primeros 30 cuadros posteriores deben permanecer
   así. Sólo interesa un final en NoSpeech exactamente en +32 con uno o dos
   cuadros finales consecutivos de voz, sin ninguna otra voz según ambos
   contadores del endpoint. Los cuadros son de 80 ms.
2. Exigir conjuntamente VAD en [0,50, 1] y RMS en [0,006, 1] para reconocer
   voz en los dos lados. El corte de VAD es el de escucha y el mínimo de
   energía coincide con el piso absoluto usado para extender el comienzo
   de voz en `runtime.rs`. Una señal por sí sola no basta.
3. Observar el siguiente cruce primario que la sala acepte por sus reglas
   normales. Debe conservar todo lo posterior al rechazo, con al menos un
   cuadro nuevo de voz inmediata y tres de voz contigua en total, contando
   el cruce si es vocal. Para un detector tardío se admiten hasta dos cuadros
   de fondo al final, incluido el cruce (en LP2 con pausa cae en el segundo).
   Un reinicio del habla tras la pausa rompe la prueba. La ventana total
   desde el primer cuadro perdido hasta el cruce, ambos incluidos, es de
   como máximo 15 cuadros, el historial ordinario. Se consume una sola vez.
4. Descartar el indicio ante discontinuidad, pérdida de marca o cambio de
   demanda, salida o eco, interrupción, continuación, relevo, intento
   secundario o entrega interpuesta. No reutilizarlo en otro turno. Conservar
   sólo estado y contadores acotados, sin PCM, texto ni identificadores.
5. Tras el cierre y el arbitraje, sólo una victoria primaria directa, sola
   e inequívoca admite la marca adicional. Conservar todas las marcas previas.
   No cambiar la apertura ni los relojes de reclamos, ventana de continuación,
   reservas, presión del guard, límites de audio, VAD, RMS, contexto de revisión
   ni datos enviados. El único cambio permitido es marcar el corte. El bit
   se agrega después de consumir la evidencia de selección, nunca durante
   el cálculo del endpoint ni en una publicación secundaria.

### Criterios y controles

Sobre el mismo LP2 y sin editarlo, exigir exactamente ocho transiciones de
corte de 0 a 1, todas y sólo en cruces propios con pulso e inicio +31 o +32.
Verificar igualdad de las otras 29 columnas y de las 128 filas restantes.
Ninguna publicación nueva, perdida o duplicada. En particular, las 16 del
disparo anterior permanecen fuera de esta hipótesis. Si la propuesta cumple,
se habrá advertido un comienzo ausente. No se habrá recuperado el nombre.

Probar aparte una y dos pérdidas, continuidad, niveles y VAD limítrofes,
golpes y silencios, vigencia, consumo único, cortes de sesión y vetos.
Comparar también controles sin pulso y sin segundo cruce, entregas y marcas
previas. Repetir los bancos de control del integrador antes de decidir.
Un aumento de vetos a pedidos íntegros es un riesgo incluso con una mejora
de LP2. Ningún resultado habilita acciones ni despliegue.

```sh
cargo test --locked -p nexa-audiod --lib onset_debt
cargo test --locked -p nexa-audiod --test room_pipeline onset_debt
cargo test --locked -p nexa-audiod --features voice-lab --test capture_pressure -- --ignored --nocapture
```

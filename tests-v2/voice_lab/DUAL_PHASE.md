# SF-W2 · Captura completa con una segunda fase acústica

## Protocolo del 17 de diciembre de 2026, anterior al primer envío de MA1

Pregunta. Si dos fases de la misma señal completan un cuadro en instantes
diferentes, ¿se recuperan más órdenes completas o se exponen más controles?

En [SF-W1](WAKE_PHASE.md) cuatro de las 16 peticiones de la pareja 0
dependieron de la fase. Conservar la pareja como exploración y evaluar
aparte las otras 19 de [MA1](MAC_TRANSFER.md). MA1 ya se midió en otras
pruebas. No es una validación independiente ni una muestra de la casa.
Cada dirección contiene las mismas 320 peticiones y sus 320 controles.
No sumar órdenes de las dos direcciones para aumentar la muestra.

* Productor `df98dc97b83f48eb8965e7c2960c45feaa74db93` con el ensayo ignorado
  [synthetic_dual_phase](../../crates/nexa-audiod/tests/voice_lab/dual_phase.rs).
  Usar la implementación normal de captura simulada, el mismo verificador
  adicional, reloj virtual sin interrupción ni espera adicional, umbrales
  0,40 y 0,55. CPU con los pesos locales de MA1, sin P12 ni caché de
  inferencia. En ambos brazos se conserva el audio inicial, el detector
  original en frío, el VAD y los dos ritmos originales.
* `single` deja las dos vistas como estaban. `dual` añade otras dos,
  sólo para el máximo secundario. Al reiniciar, alimentar el segundo
  banco con tres cuadros nulos antes del primer cuadro real, sin
  publicar sus puntuaciones. El desplazamiento fijo de 384 y 768
  muestras equivale a 0,3 y 0,6 cuadros de sus respectivos relojes.
  Entre valores enteros de 1 a 9, tres es el menor que deja a ambas
  vistas a 0,3 cuadros o más de la alineación original. No buscar
  la mejor fase de cada grabación. El nuevo banco también vive tres
  cuadros más, de modo que el contraste incluye su calentamiento.
* Pasada primaria en orden del manifiesto, `single` y después `dual`.
  Repetir en orden inverso de casos y brazos. Cada ejecución en un
  proceso independiente. No hay permisos adicionales para actuar.
  No se usan contactos de red, micrófonos o instalaciones reales.
* Medir ganados y perdidos de cruces, detección, publicación, primera
  ventana íntegra, final en silencio, controles antes no publicados,
  exposición adicional, cambios de intervalo y repeticiones. Informar
  diferencias entre órdenes sin sustituir la primera pasada. Medir
  duración del detector por cuadro y su cola sobre 80 ms, y el tiempo
  de verificación de las entregas. Los cuadros iniciales de preparación
  no pertenecen al reloj de inferencia por cuadro.
* Si el nuevo banco altera la primaria, reduce el máximo secundario,
  pierde peticiones, duplica publicaciones, añade exposiciones de control
  o depende del orden, no promoverlo. Estos resultados no autorizan por
  sí solos un cambio de producción. La segunda parte compara también
  reconocimiento y casa simulada, conservando cada veto.

Usar el directorio privado de MA1 en Linux y comprobar antes y después
todos los pesos de reconocimiento y de Parakeet contra
`44fa430a1f83fe453e65848fd15c3dccdda70f5aaf36cda7fcd98e0e0a9d2ed8`
del listado de entradas original. Ejemplo para una de las cuatro
combinaciones con el mismo ejecutable recompilado desde el productor.
No definir `NEXA_LAB_*` ni `NEXA_SFW2_REVERSE` en la pasada primaria.
En la inversa usar `NEXA_SFW2_REVERSE=1` y destinos nuevos.

```sh
export NEXA_SFW2_ROOT="$L" NEXA_SFW2_ARM=single
export NEXA_SFW2_OUT="$L/sfw2-run1-forward-single.jsonl"
export ORT_DYLIB_PATH="$L/assets/lib/libonnxruntime.so" CUDA_VISIBLE_DEVICES=""
cargo test --locked --offline -p nexa-audiod --features hardware,voice-lab \
  --test voice_lab -- --ignored --exact synthetic_dual_phase --nocapture
```

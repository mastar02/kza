# HF211 · Qué se entiende al volver a una onda sin filtrar

## Alcance

Extensión del 21 de diciembre de 2026 UTC. Sobre las 216 posiciones
sintéticas de HF208 y después de observar la cobertura de HF204, medir
cada oferta propuesta por las tres políticas de HF208. No reinterpretar
los descartes ni la primera entrega del original. No se estiman aquí
efectos domésticos ni permisos. No usar el conjunto para validar mejoras
independientes ni mezclarlo con una prueba de campo.

## Señales y lecturas

- Autenticar íntegros el informe de HF208 y el índice de HF204. Recuperar
  en ambos órdenes cada intervalo ofrecido sobre las tres ondas de HF204
  con las muestras y sus claves f32 exactamente iguales a HF208.
- En cada política, fondo y posición medir el mismo tramo en la onda sin
  filtrar, en WebRTC 1 y en Speex −12 dB, incluso cuando la política que
  lo encontró empleó otro filtro. El conjunto de muestras únicas para
  inferencia no sustituye al denominador por posición.
- Usar el método local de CPU de LP200 con un hilo por proceso y sin CUDA,
  precisiones int8_float32 y float32 por separado. Leer Turbo, WLA1 y WLA2
  en orden directo e invertir tanto el orden de brazos como el de señales
  en la segunda pasada. Medir coste y estabilidad por separado.
- Reutilizar las referencias VD54 de FT97 y la interpretación inerte de
  FT58. Comparar contra la onda sin filtrar de la misma oferta, con WER,
  nombre inicial, cobertura nominal, intención, valores, propuestas en
  controles y vetos por posición. Mantener los grupos originales, incluso
  para el apagado local. Las políticas sin ofertas quedan identificadas.
- Informar cada exposición de controles, cada cobertura incompleta, las
  pérdidas y ganancias y discrepancias entre órdenes. No elegir el mejor
  ajuste caso por caso. Un acierto de palabras no autoriza por sí mismo
  una acción ni acredita una propuesta de intención. El informe no puede
  cambiar configuración del hogar o aplicar una promoción.

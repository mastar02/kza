# Contraste acústico v2 con controles por hablante

## Prerregistro

**Estado experimental.** Protocolo escrito antes de implementar y medir v2.
El ajuste v1, con SHA-256
`16e4ec4f4953456d5f28bde55ebbcff955c07fc9878aa8aefc204a6f35c76df7`,
registró en los hablantes excluidos 561/576 cruces en positivos, 55/180
en ambiente, 336/576 en rivales, 38/108 en rivales aislados y 33/108 en
menciones posteriores. El corte de v1 se eligió usando solo sensibilidad.
Su bloqueo posterior en ajuste motivó este experimento. No se reutilizan
puntuaciones, cortes exploratorios, modelos ni ondas de aquella corrida.

Se preservan los archivos y las huellas v1. En su segunda pasada v1 toma
el mejor paso del intervalo válido y sus vecinos inmediatos. En los extremos
eso incluye un paso fuera del intervalo, pese al comentario de la función.
V2 usa los tres pasos contiguos válidos más próximos al mejor paso. Si
el pico cae al principio o al final, toma los tres primeros o los tres
últimos respectivamente. Así conserva el peso positivo por ejemplo.

1. Conservar el inventario, las tres voces Piper, los perfiles, las semillas,
   la representación OWW de 12 × 96 y las dos regresiones logísticas de
   [v1](WAKE_CONTRAST.md). Volver a sintetizar las 1.548 señales. Entrenar
   tres veces excluyendo cada vez un hablante completo antes de normalizar,
   localizar picos y entrenar. P12 solo interviene en la comparación. Usarlo
   para calibrar mezclaría las voces de ajuste con las excluidas.
2. Para cada voz excluida obtener el máximo logit por señal completa.
   Los positivos comienzan con Nexa. Rivales, rivales aislados, ambiente y
   menciones posteriores integran el grupo negativo. Cada texto contiene
   los tres perfiles con el mismo peso. Calcular un corte por voz que
   minimice la siguiente pérdida balanceada, con costo doble del falso
   cruce. La pérdida suave considera el margen y evita escoger un punto
   entre dos aciertos contiguos de una grilla.

   `media_positivos softplus(corte − pico) + 2 × media_negativos softplus(pico − corte)`

   La derivada es estrictamente creciente. Usar su raíz por bisección.
   La mediana de las tres raíces limita la influencia de una voz atípica.
3. El corte final será el mayor de cero, esa mediana y el segundo pico
   ambiental más alto de cada voz más 0,002 unidades de logit. El suelo
   cero exige evidencia positiva en el clasificador. La última cota tolera
   un caso ambiental extremo por voz y deja margen para el redondeo del
   puntaje frente a la tolerancia de exportación de 0,00001. Registrar
   por separado todos los cruces de calibración. Este mecanismo sustituye
   las metas internas de sensibilidad de v1. Los requisitos de evaluación
   siguen vigentes. Los 60 ejemplos ambientales por voz son aumentos de
   20 textos y no constituyen una garantía estadística.
4. Ajustar el clasificador final con las tres voces. Incorporar el corte
   al intercepto, verificar la salida ONNX y congelar cabeza e informe
   por SHA-256. Comparar siempre con P12 a 0,90 en float32. Aplicar los
   bloqueos de v1 sin excepción. En ajuste se exigen al menos 98 aciertos
   de 102, sin perder detecciones totales frente a P12 ni aumentar cruces
   sin nombre o anticipados. Si falla, no abrir reservas. En `guard` se
   exige menos de 15/288 cruces sin nombre y mejora frente a P12. En
   `holdout` se mantiene la exigencia de no retroceder frente a P12.
   La segunda reserva permanece cerrada. No ajustar el corte por banco.
5. Permitir como diagnóstico independiente el conjunto cerrado de 528
   audios sintéticos de `name_controls.py`. Sus voces coinciden con ajuste.
   Se procesa solo después de congelar el modelo. Medir por separado los
   rivales, las menciones posteriores, los cortes y las pérdidas completas
   del contexto. Usar 30 bloques de silencio anteriores, redondeo a bloque
   y diez posteriores, con máximos desde el primer bloque de la señal.
   Las copias idénticas de una misma orden con prefijo perdido deben dar
   el mismo resultado. Nunca contarlas como falsos positivos intactos.
   Este diagnóstico no habilita ni sustituye ninguna evaluación.

La detección de un sonido no clasifica la intención. En particular, una
mención a mitad de frase o una negación recortada pueden producir el mismo
sonido que una invocación. Ninguna puntuación autoriza una acción o una
promoción. Todo el ensayo queda fuera de producción.

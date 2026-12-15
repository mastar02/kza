# Contraste con las salas que no se activaron

## Protocolo anterior a observar los niveles por intervalo

**Estado** `proposed` · ensayo de laboratorio del 15 de diciembre de 2026.
Se conocen las elecciones de la matriz de P12 con recuperación de pareja
de `a284abf0`. En la hipótesis con cuatro cabezas adicionales hubo 32
elecciones de origen incorrectas sin reserva entre 2040 variantes con
origen definido. Solo ocho de las 32 eran activaciones sin competidores.
No son 2040 frases distintas. Son 51 entradas del banco sintético de
ajuste con cinco perfiles, cuatro rotaciones y dos órdenes de entrega.
La referencia de este ensayo ya se miró. Su función es explorar una
hipótesis y comprobar regresiones. No es una validación ciega.

Se pregunta si hay voz más destacada en otro canal durante el mismo
intervalo, incluso en ausencia de activación de ese canal. La regla solo
puede transformar una elección clara en una duda. No cambia la grabación,
no resuelve una duda anterior, no concede permiso, no consulta la casa
y no propone un comando. No usa el origen conocido, los niveles del
generador, el impulso simulado, el comienzo anotado ni la voz de referencia
para decidir. La identidad de sala se necesita solo para situar los
cuatro canales en el eje temporal común y distinguir al que publicó.

1. Repetir el ensayo con el detector primario, la competencia de P12
   adicional en el escritorio y esa misma competencia en las cuatro
   salas. Los dos últimos son contrafácticos. Pedir igualdad de entradas,
   modelos, trazas y resultados por fila con el ensayo anterior. Solo se
   admite el cambio de orden de eventos concurrentes. Fijar los informes
   por SHA-256. Las dos primeras huellas corresponden a la prueba corta
   de funcionamiento. Las dos últimas al ensayo completo.
   - `80e8721eccf66f86c2e8f6b0c82d345435b6b787d0a3274ea3081598e100b5f8`
   - `91db0109402188acc81bf1da44371b0672df834d9511128d05b04ff1c8817498`
   - `e4391665ef9f24128769cf5a1aa7a1fafbe9eefc19daedf89e37f7a1e7f91ada`
   - `7a90ae7e2ea45acbab5c645a093bae486ed60e6c1aee6cf20833015eb51b64a0`
2. Situar el PCM de cada publicación por coincidencia única a nivel de
   bits con cuadros consecutivos de la sala publicada. Una posición
   indeterminada invalida el ensayo. Excluir el último cuadro de la
   publicación. El controlador termina de entregar el cuadro anterior
   en los cuatro canales conectados antes de avanzar al siguiente. La
   presencia se comprueba hasta el último cuadro retenido inclusive.
   No leer del futuro. No interpolar cuando falta un canal.
3. Usar en cada canal su RMS de 80 ms y el VAD Silero que vio la matriz.
   Estimar el piso con `NoiseFloorTracker` sobre la historia anterior.
   Incorporar al historial solo cuadros no nulos con VAD inferior a 0,20.
   Con VAD de al menos 0,50 y RMS al menos 1,8 veces el piso, el valor
   del cuadro es el RMS dividido por 1,8 veces el piso. El resto vale
   cero. En el intervalo retenido, puntuar cada terna de cuadros contiguos
   por el menor valor de los tres. Elegir la mejor terna del publicador.
   En empate, la primera. Exigir valor positivo.
4. En cada otro canal buscar la mejor terna positiva dentro de ese mismo
   intervalo y con inicio a no más de dos cuadros del elegido. Sin
   coincidencia de voz su valor es cero. Tomar el máximo de los tres
   canales. Medir por separado los cambios de las dos reglas siguientes.
   En ambas, si falta un canal en el intervalo o el publicador no acredita
   voz sostenida, marcar la elección como dudosa por evidencia incompleta.
   - Contradicción si el otro valor alcanza raíz de dos veces el ganador.
   - Margen insuficiente si el ganador no supera estrictamente raíz de
     dos veces el otro valor.
5. Informar todas las transiciones de cada brazo por perfil, origen y
   condición de activación solitaria. Contar ausencias y múltiples
   publicaciones sin tratarlas como elecciones de sala. Separar empate,
   desconexión y silencio. Una recuperación por otro canal no demuestra
   que se sepa dónde estaba el hablante. No contar una pregunta como
   éxito de localización. No atribuir acciones ni latencia de servicio.

Para continuar con una prueba de esta regla en el flujo nativo se exige
vetar todas las elecciones erróneas claras sin perder ninguna correcta
clara en los tres brazos del ensayo completo. No se admiten duplicados,
publicaciones en silencio, ni elecciones claras ante empate o al perder
el canal de origen. Sin cambios a la configuración de producción. Un
resultado favorable requeriría otros audios, relojes independientes,
desconexiones y ganancia reales antes de evaluar una promoción.

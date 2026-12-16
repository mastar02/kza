# AC1 · Desfase de las envolventes de dos canales

Estado propuesto para el laboratorio. Protocolo previo a implementación y
medición, base `79ec300a04517c19872ccee475714b6b4d0c21df`. Solo compilación
de pruebas. La hipótesis es que un desplazamiento común mayor que la
protección de [PW1](PAIRED_WINDOWS.md) puede producir indicios de caída
en ambos canales aun cuando falte el mismo tramo en las dos señales.

La magnitud de los retardos del XVF real no está establecida. Los perfiles
de señal y ganancia son construcciones sintéticas. Este experimento no
identifica voz, hablante, sala, daño, origen físico ni autorización.
No cambia el audio, la escucha, la acción ni los contadores de producción.

## Medición por recorte

* Mismo contrato de entrada de PW1. La pareja neutra usa 16 kHz, activo
  F32LE exactamente S16/32768 y alternativo S16LE. Rechazar la pareja
  completa ante errores de formato o longitud. De 1 a 87 cuadros de
  80 ms, máximo 6,96 s bajo el límite de 7 s.
* Obtener RMS por cada 160 muestras contiguas sin solapamiento. El signo
  de la onda no influye. No centrar ni escalar el PCM. Usar correlación
  de Pearson centrada entre envolventes, insensible a un factor global
  positivo en cada canal. Las condiciones de señal medible sí dependen
  del nivel. Abstenerse con menos de 30 cuadros o con alguna muestra de
  magnitud ≥ 32441 en cualquier canal. No interpretar una señal saturada
  como evidencia temporal limpia.
* Exigir en cada mitad de cada canal al menos 20 tics con RMS ≥ 512,
  al menos 12 tics ≤ 0,5 veces la media local y 12 ≥ 1,25 veces esa media.
  Entre ambos niveles exigir cuatro transiciones completas ascendentes
  y cuatro descendentes, ignorando muestras intermedias. Abstenerse si
  una envolvente completa o alguna de sus mitades revela autocorrelación
  ≥ 0,90 con un retardo de 2 tics a la mitad de su longitud. Es un filtro
  de repetición conservador, capaz de rechazar también patrones legítimos.
* Separar la señal en dos mitades temporales disjuntas de igual duración.
  En cada mitad buscar los 27 desplazamientos enteros de −13 a +13 tics
  con el mismo número de observaciones. El primer canal omite 13 tics en
  cada borde y se lo compara con el segundo adelantado o retrasado.
  Repetir al intercambiar los canales. Una mitad solo vota si en ambos
  sentidos el mejor coeficiente es ≥ 0,93, supera al segundo por ≥ 0,05,
  los desplazamientos son opuestos y ambos de magnitud ≤ 12 tics.
  Los extremos de búsqueda son controles de borde. Una varianza nula
  impide validar la estimación. Para diagnosticar concordancia a cero
  contar mitades con coeficiente ≥ 0,93 en ese punto.
* Requerir dos votos idénticos. Conservar solamente los dos contadores
  de mitades, el desplazamiento grueso o abstención y, solo al estimar,
  la comparación agregada de PW1. El signo positivo indica que el canal
  alternativo llegó después. Comparar siempre los mismos tics del activo,
  quitando 12 por extremo. Aplicar ese mismo soporte del alternativo
  primero sin desplazar y luego con el desplazamiento estimado. Los dos
  casos tienen exactamente los mismos denominadores. Las fases de 0 y
  10 ms se leen por separado. No combinar los recuentos, interpolar,
  rellenar extremos ni conservar posiciones o curvas.

## Controles y descarte

Generar en memoria portadoras de signo alterno, envolventes irregulares
construidas por una secuencia entera determinista y un centro fuerte
sostenido para introducir huecos de 40 ms. Medir los casos en los dos
sentidos, sin escoger el sentido que más reduzca los recuentos.

1. Exigir desplazamiento correcto para cada valor entero de −120 a
   +120 ms en pasos de 10 ms, también al invertir polaridad y modificar
   ganancia por factores 0,5 o 2 dentro del intervalo admisible. Incluir
   una perturbación acotada independiente y comparar con señal limpia.
2. Con un hueco común a ambos a ±100 ms, PW1 a cero debe indicar huecos
   en ambos sentidos. La alineación debe eliminar esos indicios en las
   dos fases. Ante un hueco unilateral debe conservar el indicio y su
   dirección. A cero exigir igualdad de los recuentos con la referencia
   para el mismo soporte central. Verificar el desenlace conocido aun
   si el estimador se abstiene, contabilizando la abstención como fallo.
3. Exigir abstención en silencios, nivel insuficiente, portadoras
   estacionarias, ruido independiente, repetición periódica, intervención
   aislada, recorte corto, saturación, retardos de ±130 ms, cambio de
   retardo entre mitades y mezcla de interferentes sin pareja dominante.
   Probar entradas defectuosas también sobre tramos que no se puntúan.
4. Medir por separado el paso puro en release sobre 87 cuadros tras
   diez calentamientos y 201 repeticiones por perfil. Registrar p50,
   p95, p99 y máximo de pared para éxito y abstención. Referencia
   operativa de descarte si p95 supera 5 ms en el host Linux de prueba.
   No incluir generación, descifrado, comprobación de permisos ni E/S.

Un fallo de cualquier control de signo, cobertura o abstención descarta
la propuesta tal como se registró. El resultado no identifica voces.
Una fuente de ruido con envolvente común puede pasar el contraste.
Un retardo variable, un desfase entre tics o un procesamiento no lineal
pueden impedir decidir. Ningún conteo se aplica a datos personales ni
justifica integrar el diagnóstico en producto.

## Reproducción y alcance de las pruebas

Protocolo original en `91bba90b01a8186b2ff2b31f8ebb5d176e625cfd`.
El único enlace desde PW1 es un módulo privado `#[cfg(test)]`. Las
pruebas construyen ambas señales localmente y no reciben entradas. Para
ejecutarlas en Linux desde la raíz del proyecto, en la cuenta de desarrollo
y con las dependencias del proyecto ya presentes, usar

```sh
cargo test --locked --offline -p nexa-brain --lib channel_envelope:: -- --test-threads=1
cargo test --locked --offline --release -p nexa-brain --lib channel_envelope::tests::envelope_cost -- --ignored --nocapture --test-threads=1
```

La grilla central incluye 25 retardos por cuatro condiciones de nivel,
polaridad o perturbación y dos sentidos de entrada. Son 200 evaluaciones
de una misma envolvente construida, con dependencia entre ellas. El
control de huecos compara también los dos conteos de PW1 con los de las
fuentes conocidas antes de aplicar el retardo. En 87 cuadros, el soporte
interior de 84 cuadros contiene 336 bloques en fase y 335 desplazados.

En el control sintético de ±100 ms con una pausa común de 40 ms, a
desfase cero se obtuvieron dos bloques de indicio en cada canal en la
primera fase y uno por canal en la segunda. Tras alinear, cero en ambos.
Con una sola caída se conservaron respectivamente dos y uno en el lado
afectado. Es un contraejemplo de construcción a interpretar el indicio de
PW1 como prueba de una pérdida. No estima la frecuencia ni el retardo en
equipos físicos.

Como controles complementarios al protocolo, una copia desplazada 5 ms
produjo abstención en esta envolvente. Dos secuencias con signos aleatorios
independientes y la misma modulación de amplitud permitieron identificar
su desplazamiento de 40 ms. La concordancia mide tiempo de la envolvente
y puede existir sin habla. No sirve como verificador de voz.

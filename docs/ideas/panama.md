# Idea a futuro: plan de inversión sencillo para Panamá

**Estado:** solo documentado, nada construido. Investigación del 28 de diciembre de 2026.

## La idea

Ayudar a una persona común en Panamá, sin cuenta en la bolsa y con poco dinero al mes, a ahorrar e invertir a largo plazo. Sin elegir acciones, sin jerga y sin prometer ganancias.

La persona responde cuatro preguntas: cuánto puede guardar al mes, si ya tiene un fondo de emergencia, para cuándo necesita el dinero y qué caída aguantaría sin vender. La app le dice en qué escalón está y cuál es el siguiente paso.

## Lo que se aprendió: el coste de enviar el dinero decide

Ejemplo con 50 USD guardados cada mes entre febrero de 2017 y diciembre de 2026 (5,950 USD en total). Se supone un coste fijo de 40 USD por cada envío al exterior; es una cifra de ejemplo que hay que confirmar con cada banco.

| Cómo se envía | Pagado en envíos | Final con SPY | Final con 60/40 |
| :--- | ---: | ---: | ---: |
| Sin coste (referencia) | 0 | 12,650 | 9,454 |
| Cada mes, 40 USD | 4,760 | 2,530 | 1,891 |
| Cada 3 meses, 40 USD | 1,600 | 9,247 | 6,906 |
| Cada 6 meses, 40 USD | 800 | 10,656 | 8,032 |
| **Cada 12 meses, 40 USD** | **400** | **11,088** | **8,467** |
| Cada mes, 5 USD | 595 | 11,385 | 8,508 |

- Enviar 50 USD cada mes pagando 40 hace perder dinero incluso en años muy buenos. Juntarlo y enviarlo una vez al año recupera la mayor parte.
- **Regla propuesta:** juntar el dinero y enviarlo una vez al año, o dos si se ahorran 200 USD al mes o más. Con 50, 100 o 200 USD al mes, enviar cada 6, 8, 10 o 12 meses dio resultados parecidos (5% de diferencia como mucho). Esperar varios años para bajar más el coste no compensó.
- Antes de impuestos y con rebalanceo anual. Fueron años muy buenos para SPY: no es una previsión.

## Escalones

| Escalón | Para quién | Qué haría | Por qué |
| :--- | :--- | :--- | :--- |
| 0. Base | Deudas caras o sin fondo de emergencia | Pagar deudas y juntar de 3 a 6 meses de gastos en una cuenta de ahorro | Evita vender en el peor momento |
| 1. Local | Poco ahorro mensual o dinero que hará falta en menos de 5 años | Plazo fijo en un banco local; plan de jubilación voluntario si paga impuesto sobre la renta | Sin envíos al exterior ni bolsa |
| 2. Bolsa simple | Ya tiene la base y un plazo de más de 5 años | Un solo fondo del S&P 500 o un 60/40, en un bróker con fracciones | Diversificado, barato y sin elegir acciones |

**Ventaja de Panamá:** se usa el dólar, así que invertir en Estados Unidos no añade riesgo de cambio.

**V7 no forma parte de esta idea.** No supera a SPY ni al 60/40 en Sharpe, y sus 50 acciones cambian cada mes.

## Datos encontrados

Se leyeron extractos en un buscador, no los documentos completos. Hay que confirmarlos todos antes de construir.

| Tema | Dato | Fuente |
| :--- | :--- | :--- |
| Renta en Panamá | Las personas solo pagan por renta de fuente panameña; los primeros 11,000 USD al año están exentos | [PwC](https://taxsummaries.pwc.com/panama/individual/taxes-on-personal-income) |
| Ahorro y plazo fijo | Los intereses de bancos establecidos en Panamá están exentos | [PwC](https://taxsummaries.pwc.com/panama/individual/taxes-on-personal-income) |
| Plan de jubilación | Aportes deducibles hasta el 10% del ingreso bruto, con tope de 15,000 USD al año | [Ley 10 de 1993](https://www.superbancos.gob.pa/documentos/fiduciarias/leyes/Ley_10_Jubilacion.pdf), [PwC](https://taxsummaries.pwc.com/panama/individual/deductions) |
| Ley 926 de 2026 | Grava ciertas rentas pasivas del exterior; según los análisis, solo a entidades de grupos multinacionales | [Gaceta Oficial](https://www.gacetaoficial.gob.pa/storage/gacetas/2026/05/30534_B/102942.pdf), [Icaza](https://icazalaw.com/es/2026/06/nueva-ley-de-sustancia-economica-en-panama/) |
| Dividendos de EE. UU. | Retención general del 30% a no residentes, salvo tratado | [IRS](https://www.irs.gov/individuals/international-taxpayers/federal-income-tax-withholding-and-reporting-on-other-kinds-of-us-source-income-paid-to-nonresident-aliens) |
| Herencias en EE. UU. | Un no residente con más de 60,000 USD en activos de EE. UU. debe declarar; cuentan las acciones de sociedades de EE. UU. | [IRS](https://www.irs.gov/instructions/i706na) |
| Fondos UCITS de Irlanda | El fondo paga 15% sobre los dividendos de EE. UU., en vez del 30% | [State Street](https://www.ssga.com/us/en/institutional/insights/considerations-for-non-us-investors-us-etfs-vs-irish-ucits) |
| Fondo local | Fondo General de Inversiones: mínimo 5,000 USD y comisión de 1.0625% | [Banco General](https://www.bgeneral.com/wp-content/uploads/2025/12/FGIN%20Noviembre%202025.pdf) |
| Cuenta de inversión local | Mínimo de 100,000 USD en Banco General | [Banco General](https://www.bgeneral.com/inversiones/cuentas-de-inversion/) |
| Bróker del exterior | Interactive Brokers: sin depósito mínimo y disponible en Panamá, según comparadores; ofrece fracciones | [Rankia](https://www.rankia.co/blog/trading-desde-cero/7207493-mejores-brokers-invertir-panama), [IBKR](https://interactivebrokers.com/en/index.php?f=46380) |
| Hapi | Desde 5 USD en fracciones; unos 0.15 USD por operación | [Finantres](https://finantres.com/como-invertir-en-acciones-fraccionadas-desde-panama/) |

Los comparadores de brókeres suelen cobrar comisión por recomendarlos. Las apps de acciones "tokenizadas" no venden la acción misma: habría que revisar su custodia y regulación antes de mencionarlas.

## Límite legal

La ley panameña define al asesor de inversiones como quien, **por una remuneración**, se dedica a asesorar a otros sobre comprar o vender valores, o publica informes sobre ellos. Para ejercerlo hace falta licencia de la Superintendencia del Mercado de Valores ([texto único](https://supervalores.gob.pa/files/Ley/LEY-DEL-MERCADO-DE-VALORES.pdf)).

- Para uso personal no se ve problema.
- Si se ofrece a otras personas: contenido educativo y calculadora general, gratis, sin comisiones de brókeres, sin manejar dinero ni enviar órdenes.
- Antes de publicarlo, y sobre todo antes de cobrar, consultar a la Superintendencia o a un abogado.

## Por averiguar

- [ ] Coste y tiempo reales de una transferencia internacional en 3 o 4 bancos de Panamá, y si hay una vía más barata (ACH, tarjeta, Yappy).
- [ ] Qué brókeres aceptan hoy a residentes en Panamá, confirmado en sus páginas oficiales, y qué documentos piden.
- [ ] Fondos locales con mínimo de 1,000 USD o menos, su comisión y su registro.
- [ ] Mínimos y comisiones de los planes de jubilación voluntarios.
- [ ] Tasas actuales de plazo fijo por plazo.
- [ ] Que Panamá no tiene tratado de renta con EE. UU. (se cree que no) y qué declara una persona con cuenta en el exterior.
- [ ] Si los fondos UCITS quedan fuera del impuesto de herencias de EE. UU. y qué bróker los vende en Panamá.
- [ ] Texto vigente de la Ley 926 y de la Ley del Mercado de Valores.

## Primera versión, cuando toque

1. **Una página en español y para celular** con las cuatro preguntas y el escalón resultante.
2. **Calculadora de envíos:** cuánto juntar antes de enviar, según el coste del banco de cada persona.
3. **Resultados con rangos:** un caso malo, uno medio y uno bueno, incluida la peor caída. Nunca una sola cifra.
4. **Recordatorio anual** para volver a los porcentajes elegidos.

Probarla con 3 a 5 personas que nunca hayan invertido. Si no entienden el siguiente paso en 5 minutos, hay que simplificarla.

Fuera de alcance: enviar órdenes, guardar dinero o datos personales, recomendar acciones sueltas y prometer rendimientos.

*Nota de investigación, no asesoría financiera, fiscal ni legal.*

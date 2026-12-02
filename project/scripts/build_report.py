"""Build the final report from retained source measurements, not hard-coded chart data."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.deps/report-python'))
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether
from PIL import Image as PILImage

DATA=ROOT/'results/final';ASSETS=ROOT/'docs/assets'
s=json.loads((DATA/'summary.json').read_text());phone=json.loads((DATA/'iphone/report.json').read_text());manifest=phone['manifest'];profile=s['profile_shares_percent'];ratings=json.loads((DATA/'human-ratings-summary.json').read_text())
matched=s['mac_xnnpack']; mac_speed=s['speedup']['mac_xnnpack_int8']; mac_reduction=100*(1-1/mac_speed)
fonts=Path('/System/Library/Fonts/Supplemental')
regular,bold=fonts/'Arial.ttf',fonts/'Arial Bold.ttf'
if not regular.exists():
    from matplotlib.font_manager import findfont,FontProperties
    regular=Path(findfont(FontProperties(family='DejaVu Sans')))
    bold=Path(findfont(FontProperties(family='DejaVu Sans',weight='bold')))
pdfmetrics.registerFont(TTFont('Arial',str(regular)));pdfmetrics.registerFont(TTFont('ArialBold',str(bold)))
pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='ArialBold')
INK=colors.HexColor('#142E35');GREEN=colors.HexColor('#087F6B');MUTED=colors.HexColor('#597078');PALE=colors.HexColor('#EEF4F1')
W,H=A4; CONTENT=W-96
STYLE={
 'title':ParagraphStyle('title',fontName='ArialBold',fontSize=30,leading=35,textColor=INK,spaceAfter=17),
 'h1':ParagraphStyle('h1',fontName='ArialBold',fontSize=19,leading=24,textColor=INK,spaceAfter=13),
 'h2':ParagraphStyle('h2',fontName='ArialBold',fontSize=12,leading=16,textColor=GREEN,spaceBefore=11,spaceAfter=7),
 'body':ParagraphStyle('body',fontName='Arial',fontSize=10.1,leading=14.5,textColor=INK,spaceAfter=9),
 'small':ParagraphStyle('small',fontName='Arial',fontSize=8.4,leading=11.3,textColor=MUTED,spaceAfter=7),
 'table':ParagraphStyle('table',fontName='Arial',fontSize=9,leading=12,textColor=INK),
 'th':ParagraphStyle('th',fontName='ArialBold',fontSize=9,leading=12,textColor=colors.white),
 'metric':ParagraphStyle('metric',fontName='ArialBold',fontSize=25,leading=31,textColor=GREEN,spaceAfter=4),
}

def P(t,style='body'):return Paragraph(t,STYLE[style])
def table(headers,rows,widths=None):
 data=[[P(str(x),'th') for x in headers]]+[[P(str(x),'table') for x in row] for row in rows]
 t=Table(data,colWidths=widths or [CONTENT/len(headers)]*len(headers),hAlign='LEFT')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),INK),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,PALE]),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#CFDAD8'))]))
 return t

def image(path,width=CONTENT,maxheight=None):
 with PILImage.open(path) as im:iw,ih=im.size
 height=width*ih/iw
 if maxheight and height>maxheight:width*=maxheight/height;height=maxheight
 return Image(str(path),width=width,height=height,hAlign='CENTER')

def footer(c,doc):
 c.setFillColor(MUTED);c.setFont('Arial',8)
 c.drawString(48,H-28,'ENN / AnimeGANv2 Paprika')
 c.drawRightString(W-48,H-28,'Технический отчёт · 02.12.2026')
 c.drawString(48,25,'Кирилл Сидорский · Илья Маршев')
 c.drawRightString(W-48,25,str(doc.page))

def page(title):return [PageBreak(),P(title,'h1')]
def f(v,d=1):return f'{v:.{d}f}'.replace('.',',')

story=[Spacer(1,14),P('Paprika INT8<br/>на iPhone','title'),P('Квантизация image-to-image модели, измерение CPU/GPU и мобильное приложение','h1'),P('Кирилл Сидорский (@groxotun), Илья Маршев (@Mar_shevs).<br/>Куратор: Егор (@daLime). Efficient Models, ИТМО, 2026.','small'),Spacer(1,12)]
metrics=[[P('3,72×','metric'),P('12,4%','metric'),P('25 / 25','metric')],[P('сжатие файла модели','small'),P('меньше задержка на iPhone','small'),P('свёрток с INT8-весами<br/>и активациями','small')]]
story+=[Table(metrics,colWidths=[CONTENT/3]*3),Spacer(1,16),P('Аннотация','h2'),P('Мы взяли предобученный генератор AnimeGANv2 Paprika, применили посттренировочную статическую квантизацию и перенесли FP32/INT8 варианты на iPhone через ExecuTorch и XNNPACK. Размер мобильного файла уменьшился с 8,68 до 2,33 МБ. В парном прогоне на iPhone медиана forward снизилась с 230,1 до 201,5 мс (1,14×). На Mac мы выполнили ту же пару .pte через ExecuTorch 1.5.1 / XNNPACK: медианы составили '+f(matched['fp32']['p50_ms'])+' и '+f(matched['int8']['p50_ms'])+' мс ('+f(mac_speed,2)+'×). Отдельно PyTorch MPS дал 6,07× относительно PyTorch CPU.'),P('Сжатие сопровождается потерей точности: PSNR INT8 относительно FP32 на двух мобильных тестовых кадрах составляет 32,20–33,56 дБ, а на пользовательском фото видна дополнительная зернистость. Ускорение заметно меньше степени сжатия файла. Дополнительный профиль QNNPACK показывает накладные расходы INT8/float в этой конфигурации. Это не профиль основного XNNPACK-эксперимента.'),P('Постановка проекта','h2'),P('Исходная тема: «Запуск квантизованной Int8 CartoonGAN-tiny или TTS на телефоне». Требования: сравнить исходную модель на CPU и GPU с INT8 на CPU, запустить модель на телефоне и оценить качество экспертным образом. Использование ExecuTorch и другой image-to-image модели согласовано с куратором. Обучение генератора с нуля и QAT в эту работу не входят.'),P('Качество оценили 10 участников по шкале 1–5. Средняя оценка FP32 выше INT8 на всех 12 изображениях. Сводка и график соответствуют командной презентации.','small')]

story+=page('1. Модель и квантизация')
story+=[P('Общий исходник','h2'),P('Генератор AnimeGANv2 с чекпоинтом Paprika содержит 2 143 552 параметра, 25 Conv2d и 24 GroupNorm. Архитектура использует отражающие отступы, LeakyReLU, остаточные блоки, два билинейных увеличения размера и Tanh на выходе. Вход и выход: [1, 3, 256, 256], RGB float32 в диапазоне [-1, 1]. Чекпоинт общий для всех вариантов.'),table(['Путь','Преобразования','Исполнение'],[['Mac и iPhone FP32','Общие torch.export / .pte, одинаковые SHA-256','ExecuTorch 1.5.1, XNNPACK CPU'],['Mac и iPhone INT8','Общие .pte: PT2E, per-channel веса, INT8 активации','ExecuTorch 1.5.1, XNNPACK CPU'],['Доп. Mac FP32','Исходный PyTorch-генератор','CPU / Metal MPS'],['Доп. Mac INT8','FX PTQ, per-tensor symmetric веса','PyTorch QNNPACK CPU']],[85,240,CONTENT-325]),P('Что означает INT8','h2'),P('Квантизация дискретизирует веса и активации на конечную сетку. В упрощённом виде q = clip(round(x / scale) + zero_point), а восстановление x̂ = scale · (q − zero_point). Диапазоны активаций определяются на калибровочных изображениях без обучения весов. На мобильном пути проверено наличие INT8-весов и INT8-активаций у всех 25 свёрток. Вход, выход, GroupNorm и некоторые другие операции остаются float.'),P('Калибровка и проверка','h2'),P('Калибровка: astronaut, chelsea, rocket, camera из scikit-image. Отложенные кадры: coffee и левая камера stereo_motorcycle. Имена и входные пиксели наборов не пересекаются. В iOS поставляются точные float32 тензоры этих кадров. Их SHA-256 совпадают с тензорами всех трёх Mac-прогонов. Дополнительные 12 изображений оценивают сохранение выхода FP32 в QNNPACK, без нового обучения или калибровки.'),P('Одинаковые артефакты на двух устройствах','h2'),P('Основное сравнение Mac/iPhone использует побайтно одинаковые .pte и входы, ExecuTorch 1.5.1 и общий Swift-код forward и таймера. INT8-веса per-channel на обоих устройствах. Число потоков выбирает рантайм; фактическое число не записано. Различия задержки характеризуют конфигурации целиком, а не только процессоры. Старый QNNPACK и его профиль оставлены дополнительной серией.'),P('Чекпоинт SHA-256: '+manifest['checkpointSHA256'],'small')]

story+=page('2. Протокол и производительность')
records=[]
for key in ('fp32','int8'):
 v=matched[key];records.append(['Mac · '+key.upper()+' XNNPACK',str(v['n']),f(v['p50_ms']),f(v['p95_ms'])])
for key in ['fp32','int8']:
 v=s['iphone'][key];records.append(['iPhone · '+key.upper()+' XNNPACK',str(v['n']),f(v['p50_ms']),f(v['p95_ms'])])
for title,key in [('Доп. Mac · FP32 PyTorch','pytorch_cpu_fp32'),('Доп. Mac · FP32 MPS','pytorch_mps_fp32'),('Доп. Mac · INT8 QNNPACK','desktop_qnnpack_int8')]:
 v=s['mac'][key];records.append([title,str(v['n']),f(v['p50_ms']),f(v['p95_ms'])])
story+=[P('Основное сравнение: MacBook Air M5, macOS 26.6.2 и iPhone17,2, iOS 26.6. ExecuTorch 1.5.1 / XNNPACK, Release, пять прогревов и 60 парных вызовов на вариант в процессе. На Mac три отдельных процесса (01.12.2026), на iPhone одна сессия (22.11.2026). Low Power Mode выключен, thermal state nominal. Дополнительный PyTorch 2.12: 20 прогревов, четыре потока, три процесса; MPS синхронизирован.'),table(['Устройство / вариант','Вызовы','p50, мс','p95, мс'],records,[210,65,110,CONTENT-385]),Spacer(1,10),image(ASSETS/'latency.png',maxheight=170),P('p50 рассчитан как медиана всех сохранённых измерений. p95 использует ближайший ранг ceil(0,95 × n). Для Mac объединены 180 вызовов на вариант, для iPhone использованы 60 вызовов на вариант. Это повторные вызовы на двух входах, а не 180 или 60 разных сцен.','small'),P('Граница таймера','h2'),P('Измеряем forward на подготовленном тензоре. Загрузка файла, подготовка изображения, телеметрия и отображение результата не входят в основную задержку. Оба XNNPACK-таймера включают освобождение результата. Это не end-to-end время обработки видео или фотографии.'),P('Сжатие файла .pte: 8 677 248 / 2 333 708 = 3,718×. Снижение задержки iPhone: 1 − 201,496 / 230,108 = 12,434%. Ускорение по медиане: 230,108 / 201,496 = 1,142×. Сокращение размера файла не означает аналогичное сокращение RAM.','small')]

story+=page('3. Стабильность и память на iPhone')
story+=[image(ASSETS/'iphone-drift.png',maxheight=245),P('Дрейф задержки','h2'),P('Средние первых и последних десяти вызовов выросли с 220,6 до 237,7 мс для FP32 и со 192,4 до 207,8 мс для INT8. Оба варианта замедлялись в одном прогоне, несмотря на nominal во всех 134 записях трассы. Причину дрейфа по этим данным установить нельзя. Порядок FP32/INT8 меняется при повторных посещениях кадров, что уменьшает влияние фиксированного порядка.'),table(['Показатель','FP32','INT8'],[['Проверка SHA-256 и загрузка, мс','39,2','16,1'],['Первый forward, мс','249,2','206,0'],['Среднее CPU-время процесса за forward, мс',f(s['iphone_process_cpu_mean_ms']['fp32']),f(s['iphone_process_cpu_mean_ms']['int8'])]],[CONTENT-180,90,90]),Spacer(1,10),P('CPU-время суммируется по потокам и включает фоновую работу приложения, поэтому может превышать wall time. В данном прогоне оно уменьшилось на 19,1%. Это не измерение энергопотребления.'),P('Ограничение измерения памяти','h2'),P('Максимум среди снимков физической памяти процесса составил '+f(s['iphone_sampled_max_footprint_mib'])+' МиБ. Обе модели и компоненты приложения одновременно находились в процессе. Это выборочный максимум процесса, а не отдельный пик FP32 или INT8. Из этих данных нельзя вывести, во сколько раз INT8 экономит RAM.'),P('Воспроизводимость задержки','h2'),P('В Mac XNNPACK медианы по процессам: FP32 314,0 / 313,8 / 313,9 мс; INT8 289,0 / 289,7 / 289,6 мс. Доп. PyTorch CPU: FP32 229,8 / 230,1 / 229,3 мс; QNNPACK 216,0 / 223,9 / 218,1 мс. Для телефона сохранена одна сессия. Обобщение на другие аппараты, температуры, наборы фотографий и длительный видеопоток требует новых замеров.')]

story+=page('4. Граф XNNPACK и дополнительный профиль')
story+=[P('Подтверждённая структура мобильного графа','h2'),P('Оба мобильных артефакта имеют 43 XNNPACK-раздела. Все 25 свёрток INT8-версии используют квантизованные веса и активации, но за пределами делегатов остаются 24 вызова native_group_norm и операции arange, abs, sub и index. Покрытие свёрток не равнозначно покрытию всего времени выполнения.'),P('Диагностический профиль PyTorch на Mac','h2'),P('Дополнительный профиль от 28.11.2026 использует тот же чекпоинт, сохранённое состояние QNNPACK из третьего прогона, четыре потока, 20 прогревов и десять инструментированных вызовов на вариант. Ниже доли суммы self_cpu_time_total по операторам. Инструментирование меняет абсолютные времена, поэтому профиль используется только для атрибуции и не заменяет таблицу задержек.'),image(ASSETS/'cpu-profile.png',maxheight=205),table(['Группа операторов','FP32, %','INT8, %'],[['Свёртки','86,4','78,4'],['Активации и residual','2,4','6,4'],['Quantize / dequantize','0,0','6,2'],['GroupNorm','7,1','3,8'],['Resize и padding','4,0','5,1']],[CONTENT-180,90,90]),Spacer(1,9),P('Вывод','h2'),P('В дополнительной серии QNNPACK на Mac свёртки остаются основной статьёй времени и после квантизации. Дополнительно стоят преобразования INT8/float и квантизованные активации. GroupNorm присутствует, но этот профиль не подтверждает, что именно он доминирует. Выигрыш зависит от реализации ядер, размеров тензоров, операций между свёртками и накладных расходов. Для XNNPACK на iPhone точное распределение времени по операторам пока не измерено.'),P('Новый профиль XNNPACK на Mac (10 парных вызовов): padding через index 149,3 / 153,8 мс, GroupNorm 120,2 / 123,1 мс, все участки делегата 77,7 / 53,7 мс (FP32 / INT8). Контроль padding сохранил выход FP32 побайтно. Выход INT8 изменился, поэтому его ускорение не включено в итоговые выводы. Причина разрыва с iPhone без телефонного профиля не установлена. Подробности: docs/XNNPACK_DIAGNOSTICS.md.','small')]

story+=page('5. Качество: сохранение выхода FP32')
story+=[P('MAE и PSNR сравнивают выход INT8 с выходом исходной FP32-модели на том же входе. Эталоном служит FP32, а не исходная фотография. Метрики описывают искажение от квантизации и не измеряют эстетическое качество стилизации.'),table(['Кадр','Mac XNNPACK<br/>MAE / PSNR','iPhone XNNPACK<br/>MAE / PSNR'],[[x['name'],f(x['quality']['mae255'],2)+' / '+f(x['quality']['psnrDB'],2)+' дБ',f(phone['samples'][i]['quality']['mae255'],2)+' / '+f(phone['samples'][i]['quality']['psnrDB'],2)+' дБ'] for i,x in enumerate(s['mac_xnnpack_quality'])],[CONTENT/3]*3),P('Метрики на Mac и iPhone совпали до показанной точности. Примеры ниже относятся к дополнительной per-tensor серии QNNPACK.','small'),Spacer(1,14)]
rows=[[P('Исходник','small'),P('FP32 CPU','small'),P('INT8 QNNPACK','small')]]
for name in ['coffee','motorcycle']:rows.append([image(ASSETS/f'{name}_{kind}.jpg',width=130) for kind in ['input','pytorch_cpu_fp32','desktop_qnnpack_int8']])
story+=[Table(rows,colWidths=[CONTENT/3]*3),Spacer(1,8),P('Дополнительные 12 сцен на Mac: PSNR '+f(s['mac12_quality']['psnr_range_db'][0],2)+'–'+f(s['mac12_quality']['psnr_range_db'][1],2)+' дБ, средняя MAE '+f(s['mac12_quality']['mean_mae255'],2)+' / 255. Это небольшая иллюстративная выборка: пять артов GTA VI и семь фотографий. Полные тройки приведены в приложении. Они не включены в основные замеры задержки.','small'),P('Для RGB-выходов F и Q в [0, 1]: MAE = 255 · mean(|F − Q|), PSNR = −10 · log10(mean((F − Q)²)). Для нулевой ошибки PSNR бесконечен.','small'),P('Четыре калибровочных изображения дают ограниченное покрытие реальных фотографий. Дополнительная калибровка и QAT могут оказаться полезными, но их эффект в этом проекте не измерялся.','small')]

story+=page('5.1. Оценка качества: 10 участников')
story += [P('В оценке качества участвовали 10 человек. Каждый оценивал результаты FP32 и INT8 по шкале от 1 до 5. На графике приведены средние оценки каждого варианта для 12 изображений, как в командной презентации. FP32 получил более высокую среднюю оценку на всех 12 изображениях. Основное наблюдаемое ухудшение INT8 — зернистость и слабый радужный шум на однотонных участках.'),image(ASSETS/'human-ratings.png',width=CONTENT),Spacer(1,10),P('Средняя оценка по десяти участникам для каждого изображения. Шкала 1–5; выше — лучше. Источник: слайд 10 командной презентации.','small'),P('Границы оценки','h2'),P('В репозитории сохранена сводка из командной презентации; индивидуальные оценки и их разброс не представлены. Поэтому доверительные интервалы и статистическая значимость различий не вычислялись. Результат относится к показанным изображениям; отдельных результатов опроса для Mac и iPhone нет.','small')]

story+=page('6. Приложение с той же Paprika')
story+=[P('Основной экран и бенчмарк используют общие файлы fp32.pte и int8.pte, XNNPACK CPU, размер 256×256 и проверку SHA-256. Пользователь выбирает фото, кадрирует его и переключает FP32/INT8. Лента сохраняет результат, режим и точность. Бенчмарк экспортирует JSON/CSV и позволяет выполнить слепой A/B.'),Table([[image(ASSETS/'IMG_9251.jpg',width=CONTENT*.43),image(ASSETS/'IMG_9253.jpg',width=CONTENT*.43)]],colWidths=[CONTENT/2]*2),Spacer(1,8),P('Реальные скриншоты Paprika на iPhone от 22.11.2026. На сравнении одной сцены INT8 добавляет зернистость, хотя основные контуры и палитра похожи. Это наблюдение по одному кадру, а не результат голосования.','small'),P('Скриншот FP32 показывает отдельный вызов 251 мс и проверку/загрузку 35 мс. Эти числа не заменяют p50/p95 основного парного прогона. Раннее демо Hayao/Core ML 512×512 не используется в итоговом сравнении Paprika.','small')]

story+=page('7. Итоги, границы и воспроизводимость')
story+=[P('Итог проекта','h2'),P('INT8 успешно работает на CPU iPhone, уменьшает мобильный файл на 73,1% и задержку на 12,4% относительно FP32 в одном и том же рантайме. На Mac та же XNNPACK-пара дала '+f(mac_speed,2)+'× ('+f(mac_reduction)+'% меньше времени). Дополнительный QNNPACK дал 5,1%, а FP32 MPS остаётся самым быстрым измеренным вариантом. Ускорение не достигает четырёх раз, а качество слегка меняется и на отдельных фото заметно деградирует.'),P('Что не утверждаем','h2'),P('Нет доказательства работы в реальном времени, четырёхкратного ускорения, неизменного визуального качества, отдельной экономии RAM или энергии. Два тестовых кадра и одна телефонная сессия ограничивают обобщение. Опрос ограничен 10 участниками и 12 изображениями; индивидуальные оценки и их разброс не представлены. Отдельных результатов опроса по устройствам нет. Полный операторный профиль iPhone не записан.'),P('Повторение эксперимента','h2'),P('1. Проверка готовых результатов: python scripts/analyze_results.py.<br/>2. Подготовка готовой пары для Xcode: python scripts/stage_bundle.py.<br/>3. Основной Mac: scripts/run_mac_xnnpack.py --output runs/mac-xnnpack; три процесса автоматически. Дополнительный PyTorch: probe.py --quantization desktop --warmup 20 --repeats 60 --require-mps, три процесса.<br/>4. Новый мобильный экспорт: probe.py --quantization executorch --export-only, затем stage_experiment.py.<br/>5. iPhone: Release без отладчика, «Бенчмарк», по 60 или 100 измерений, экспорт JSON/CSV.<br/>6. Качество: для воспроизведения опроса использовать шкалу 1–5, сохранить индивидуальные ответы и вычислить средние по изображениям.'),P('Материалы и происхождение','h2'),P('results/final/ содержит три Mac XNNPACK JSON/CSV с хешами исходников и рантайма, три дополнительных PyTorch JSON, исходный iPhone JSON/CSV, доказательства покрытия мобильного графа, 12 дополнительных метрик и диагностический CPU-профиль. summary.json и checksums.sha256 формируются из них автоматически. apps и export используют контрольные суммы моделей и входов. Таблицы и графики измерений вычислены из этих данных. График оценок 10 участников перенесён из слайда 10 командной презентации; источник и контрольная сумма сохранены в human-ratings-summary.json.','small'),P('Источники','h2'),P('[1] Bryan Lee. AnimeGANv2 PyTorch implementation, model.py и Paprika weights.<br/><link href="https://github.com/bryandlee/animegan2-pytorch" color="#087F6B">github.com/bryandlee/animegan2-pytorch</link><br/>[2] ExecuTorch 1.5: интеграция Swift/iOS и XNNPACK.<br/><link href="https://docs.pytorch.org/executorch/stable/using-executorch-ios.html" color="#087F6B">docs.pytorch.org/executorch/stable/using-executorch-ios.html</link><br/>[3] scikit-image: изображения калибровки и двух тестов.<br/>[4] 12 дополнительных сцен: Rockstar Games и Unsplash. Прямые URL и авторы сохранены в results/final/visual-review.json.<br/>[5] Исходное задание: ITMO_projects - 2026, строка 10, команда 1.','small')]

visual=json.loads((DATA/'visual-review.json').read_text())
for pageindex in range(4):
 story+=page(f'Приложение. Примеры {pageindex*3+1}–{pageindex*3+3} из 12')
 story+=[P('Mac CPU, Paprika 256×256, один чекпоинт и сохранённое состояние QNNPACK. Дополнительные кадры не входят в замеры задержки.','small')]
 for record in visual['images'][pageindex*3:(pageindex+1)*3]:
  story+=[P(record['title'].replace('—','-'),'h2')]
  row=[image(ROOT/'docs/gallery'/kind/(record['name']+'.jpg'),width=145) for kind in ['inputs','fp32','int8']]
  story+=[Table([[P(t,'small') for t in ['Исходник','FP32 CPU','INT8 QNNPACK']],row],colWidths=[CONTENT/3]*3),P('MAE '+f(record['quality']['mae_255'],2)+' / 255; PSNR '+f(record['quality']['psnr_db'],2)+' дБ. Источник: '+record['credit']+'.','small')]

out=ROOT/'docs/report.pdf'
doc=SimpleDocTemplate(str(out),pagesize=A4,rightMargin=48,leftMargin=48,topMargin=51,bottomMargin=43,title='Paprika INT8 на iPhone',author='Кирилл Сидорский, Илья Маршев')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(out)

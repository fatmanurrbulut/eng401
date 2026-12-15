# Hilal'in (EEE) Greedy/SUS/ExS kodunu AYNI süre oturumunda ölçmek için buraya ekleyin.
# Örnek (Hilal kodu eee_code.py ise):
#   from eee_code import greedy_select, sus_select
#   EXTRA_METHODS = {"Greedy(EEE)": lambda h, snr: greedy_select(h, 4, snr), "SUS(EEE)": lambda h, snr: sus_select(h, 4)}
# h: (K, 8) complex64 kanal matrisi, snr: dB. Fonksiyon seçilen indeksleri döndürmeli.
EXTRA_METHODS = {}

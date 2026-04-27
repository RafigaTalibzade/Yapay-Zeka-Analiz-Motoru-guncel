using Microsoft.EntityFrameworkCore;
using Microsoft.ML;
using System.Linq; // Önemli: GetTop5Phrases içindeki Select, GroupBy gibi işlemler için
using Tasarim.Core.Entities;
using Tasarim.Core.LLMmodel;
using Tasarim.Data;

namespace Tasarim.Service.Concrete.LLM
{
    public class KumelemeYoneticisi
    {
        private readonly DatabaseContext _context;

        public KumelemeYoneticisi(DatabaseContext context)
        {
            _context = context;
        }

        public async Task UrunleriKumeleVeAnalizEtAsync(CancellationToken ct = default)
        {
            // 1. ADIM: Mevcut analiz sonuçlarını hafızaya çek
            var mevcutAnalizler = await _context.LLSonuclari
                .AsNoTracking()
                .ToDictionaryAsync(l => l.UrunID, l => l.ToplamYorum, ct);

            // 2. ADIM: Tüm analiz edilmiş yorumları ürün bazlı grupla
            var tumYorumGruplari = await _context.YorumAnalizleri
                .Include(ya => ya.Yorum)
                .GroupBy(ya => ya.Yorum.UrunID)
                .Select(g => new
                {
                    UrunID = g.Key,
                    GuncelYorumSayisi = g.Count(),
                    Artilar = g.Select(x => x.Artilar).ToList(),
                    Eksiler = g.Select(x => x.Eksiler).ToList()
                })
                .ToListAsync(ct);

            var islenecekVeriListesi = new List<YorumVerisi>();

            foreach (var grup in tumYorumGruplari)
            {
                bool hicAnalizEdilmemis = !mevcutAnalizler.ContainsKey(grup.UrunID);
                bool yeniYorumVarMi = !hicAnalizEdilmemis && grup.GuncelYorumSayisi != mevcutAnalizler[grup.UrunID];

                if (hicAnalizEdilmemis || yeniYorumVarMi)
                {
                    islenecekVeriListesi.Add(new YorumVerisi
                    {
                        UrunID = grup.UrunID,
                        BirlesikYorum = string.Join(" ", grup.Artilar) + " " + string.Join(" ", grup.Eksiler),
                        HamArtilar = string.Join("|", grup.Artilar),
                        HamEksiler = string.Join("|", grup.Eksiler),
                        ToplamYorumSayisi = grup.GuncelYorumSayisi
                    });
                }
            }

            if (!islenecekVeriListesi.Any()) return;

            // 3. ADIM: ML.NET İşlemleri
            var mlContext = new MLContext(seed: 42);
            var veriView = mlContext.Data.LoadFromEnumerable(islenecekVeriListesi);
            var pipeline = mlContext.Transforms.Text.FeaturizeText("Features", nameof(YorumVerisi.BirlesikYorum))
                .Append(mlContext.Clustering.Trainers.KMeans("Features", numberOfClusters: 3));

            var model = pipeline.Fit(veriView);
            var predEngine = mlContext.Model.CreatePredictionEngine<YorumVerisi, KumeTahmini>(model);

            // 4. ADIM: Veritabanını Güncelleme (Upsert)
            foreach (var veri in islenecekVeriListesi)
            {
                var prediction = predEngine.Predict(veri);
                string duygu = prediction.SelectedClusterId == 1 ? "Pozitif" : (prediction.SelectedClusterId == 2 ? "Negatif" : "Nötr");

                var mevcutKayit = await _context.LLSonuclari.FirstOrDefaultAsync(l => l.UrunID == veri.UrunID, ct);

                if (mevcutKayit != null)
                {
                    mevcutKayit.DuyguDagilim = duygu;
                    mevcutKayit.ToplamYorum = veri.ToplamYorumSayisi;
                    mevcutKayit.TopArtilar = GetTop5Phrases(veri.HamArtilar);
                    mevcutKayit.TopEksiler = GetTop5Phrases(veri.HamEksiler);
                    mevcutKayit.SonGuncelleme = DateTime.Now;
                    _context.LLSonuclari.Update(mevcutKayit);
                }
                else
                {
                    var yeni = new LLSonuc
                    {
                        UrunID = veri.UrunID,
                        DuyguDagilim = duygu,
                        ToplamYorum = veri.ToplamYorumSayisi,
                        TopArtilar = GetTop5Phrases(veri.HamArtilar),
                        TopEksiler = GetTop5Phrases(veri.HamEksiler),
                        SonGuncelleme = DateTime.Now
                    };
                    await _context.LLSonuclari.AddAsync(yeni, ct);
                }
            }

            await _context.SaveChangesAsync(ct);
        }

        // --- Eksik olan ve hataları çözen fonksiyon burası ---
        private string GetTop5Phrases(string text)
        {
            if (string.IsNullOrWhiteSpace(text)) return "-";

            var phrases = text.Split(new[] { '|', ',', '.' }, StringSplitOptions.RemoveEmptyEntries)
                              .Select(p => p.Trim())
                              .Where(p => p.Length > 3)
                              .GroupBy(p => p, StringComparer.OrdinalIgnoreCase)
                              .OrderByDescending(g => g.Count())
                              .Take(5)
                              .Select(g => g.Key);

            return phrases.Any() ? string.Join(", ", phrases) : "-";
        }
    }
}
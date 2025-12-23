using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

class Detection
{
    public string Label { get; set; } = string.Empty; // ✅ Fixed warning
    public float Confidence { get; set; }
    public float X { get; set; }
    public float Y { get; set; }
    public float Width { get; set; }
    public float Height { get; set; }
}

class Program
{
    const float CONFIDENCE_THRESHOLD = 0.4f;
    const float NMS_THRESHOLD = 0.45f;

    static void Main(string[] args)
    {
        string modelPath = "yolov5s.onnx";
        string imagePath = "image1.jpg";
        string labelPath = "coco.names.txt"; // Make sure this file exists with 80 labels

        if (!File.Exists(modelPath) || !File.Exists(imagePath) || !File.Exists(labelPath))
        {
            Console.WriteLine("❌ One or more files are missing:");
            Console.WriteLine($"Model: {modelPath}, Image: {imagePath}, Labels: {labelPath}");
            return;
        }

        var labels = File.ReadAllLines(labelPath);
        using var image = Image.Load<Rgb24>(imagePath);
        image.Mutate(x => x.Resize(640, 640));

        var input = new DenseTensor<float>(new[] { 1, 3, 640, 640 });
        for (int y = 0; y < 640; y++)
        {
            for (int x = 0; x < 640; x++)
            {
                var pixel = image[x, y];
                input[0, 0, y, x] = pixel.R / 255f;
                input[0, 1, y, x] = pixel.G / 255f;
                input[0, 2, y, x] = pixel.B / 255f;
            }
        }

        using var session = new InferenceSession(modelPath);
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("images", input)
        };

        using var results = session.Run(inputs);
        var output = results.First().AsEnumerable<float>().ToArray();

        var detections = ParseDetections(output, labels);
        var finalDetections = ApplyNms(detections, NMS_THRESHOLD);

        Console.WriteLine("✅ Model inference completed.");
        Console.WriteLine("🔎 Detected Objects:");

        if (finalDetections.Count == 0)
        {
            Console.ForegroundColor = ConsoleColor.Yellow;
            Console.WriteLine("⚠️ No objects detected with sufficient confidence.");
            Console.ResetColor();
        }

        foreach (var det in finalDetections)
        {
            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine($"🔸 {det.Label} ({det.Confidence * 100:F1}%)");
            Console.ResetColor();
        }
    }

    static List<Detection> ParseDetections(float[] output, string[] labels)
    {
        var detections = new List<Detection>();
        int dimensions = 85; // x, y, w, h, conf, class scores...

        for (int i = 0; i < output.Length; i += dimensions)
        {
            float conf = output[i + 4];
            if (conf < CONFIDENCE_THRESHOLD)
                continue;

            var classScores = output.Skip(i + 5).Take(80).ToArray();
            int classId = Array.IndexOf(classScores, classScores.Max());
            float score = classScores[classId];

            if (score > CONFIDENCE_THRESHOLD)
            {
                detections.Add(new Detection
                {
                    Label = classId < labels.Length ? labels[classId] : $"class {classId}",
                    Confidence = score,
                    X = output[i],
                    Y = output[i + 1],
                    Width = output[i + 2],
                    Height = output[i + 3]
                });
            }
        }

        return detections;
    }

    static List<Detection> ApplyNms(List<Detection> detections, float iouThreshold)
    {
        var result = new List<Detection>();

        var sorted = detections.OrderByDescending(d => d.Confidence).ToList();
        while (sorted.Count > 0)
        {
            var max = sorted[0];
            result.Add(max);
            sorted.RemoveAt(0);

            sorted = sorted.Where(d => IoU(max, d) < iouThreshold).ToList();
        }

        return result;
    }

    static float IoU(Detection a, Detection b)
    {
        float x1 = Math.Max(a.X - a.Width / 2, b.X - b.Width / 2);
        float y1 = Math.Max(a.Y - a.Height / 2, b.Y - b.Height / 2);
        float x2 = Math.Min(a.X + a.Width / 2, b.X + b.Width / 2);
        float y2 = Math.Min(a.Y + a.Height / 2, b.Y + b.Height / 2);

        float intersection = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);
        float areaA = a.Width * a.Height;
        float areaB = b.Width * b.Height;

        return intersection / (areaA + areaB - intersection);
    }
}


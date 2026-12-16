#include <opencv2/opencv.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

enum class Enhancement
{
    None, HE, CLAHE, Gamma
};
enum class Detector
{
    Sobel, LoG, Canny
};

const std::array<std::string, 4> enhancementNames = { "none", "he", "clahe", "gamma" };
const std::array<std::string, 3> detectorNames = { "sobel", "log", "canny" };

struct Condition
{
    std::string name;
    double alpha, beta, noiseSigma;
};

const std::array<Condition, 4> conditions = { {{"original", 1.0, 0.0, 0.0}, {"low_contrast", 0.5, 10.0, 0.0}, {"mild_noise", 0.5, 10.0, 10.0}, {"strong_noise", 0.5, 10.0, 25.0}} };

struct Parameters
{
    double clipLimit = 2.0, gamma = 0.5;
    int tileGrid = 8;
    double sobelThreshold = 100.0, logThreshold = 15.0, cannyLow = 50.0, cannyHigh = 150.0, sigma = 1.0;
};

struct Metrics
{
    double precision = 0, recall = 0, f1 = 0, edgeDensity = 0, entropy = 0, rmsContrast = 0;
};

struct Annotation
{
    cv::Mat mask;
    int count;
};

struct Sample
{
    std::string id;
    cv::Mat image;
    std::vector<Annotation> truth;
};

struct Average
{
    Metrics sum;
    int count = 0;
};

constexpr int tolerance = 2;

//Load an 8-bit grayscale image and check for errors
cv::Mat loadImage(const fs::path& path)
{
    cv::Mat image = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
    if (image.empty()) throw std::runtime_error("Cannot read: " + path.string());
    return image;
}

//Generate a stable random seed from the image ID and condition
uint64_t imageSeed(const std::string& id, int condition)
{
    uint64_t seed = 14695981039346656037ULL;
    for (unsigned char c : id) seed = (seed ^ c) * 1099511628211ULL;
    seed ^= static_cast<uint64_t>(condition + 1);
    return seed == 0 ? 1 : seed;
}

//Reduce contrast and brightness, add signed Gaussian noise and clip once
cv::Mat degradeImage(const cv::Mat& image, const Condition& condition, uint64_t seed)
{
    cv::Mat result;
    image.convertTo(result, CV_32F, condition.alpha, condition.beta);
    if (condition.noiseSigma > 0)
    {
        cv::Mat noise(image.size(), CV_32F);
        cv::RNG rng(seed);
        rng.fill(noise, cv::RNG::NORMAL, 0.0, condition.noiseSigma);
        result += noise;
    }
    result.convertTo(result, CV_8U);
    return result;
}

//Apply global histogram equalization
cv::Mat histogramEqualization(const cv::Mat& image)
{
    cv::Mat result;
    cv::equalizeHist(image, result);
    return result;
}

//Apply contrast-limited adaptive histogram equalization
cv::Mat clahe(const cv::Mat& image, double clipLimit, int tileGrid)
{
    cv::Mat result;
    cv::createCLAHE(clipLimit, cv::Size(tileGrid, tileGrid))->apply(image, result);
    return result;
}

//Apply gamma correction using a lookup table
cv::Mat gammaCorrection(const cv::Mat& image, double gamma)
{
    cv::Mat lut(1, 256, CV_8U), result;
    for (int i = 0; i < 256; ++i) lut.at<uchar>(0, i) = cv::saturate_cast<uchar>(255.0 * std::pow(i / 255.0, gamma));
    cv::LUT(image, lut, result);
    return result;
}

//Select a contrast enhancement method
cv::Mat enhanceImage(const cv::Mat& image, Enhancement method, const Parameters& p)
{
    switch (method)
    {
    case Enhancement::None: return image.clone();
    case Enhancement::HE: return histogramEqualization(image);
    case Enhancement::CLAHE: return clahe(image, p.clipLimit, p.tileGrid);
    case Enhancement::Gamma: return gammaCorrection(image, p.gamma);
    }
    throw std::runtime_error("Invalid enhancement method");
}

//Detect edges using the magnitude of the Sobel gradients
cv::Mat sobel(const cv::Mat& image, double threshold)
{
    cv::Mat gx, gy, magnitude, edges;
    cv::Sobel(image, gx, CV_32F, 1, 0, 3);
    cv::Sobel(image, gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, magnitude);
    cv::threshold(magnitude, edges, threshold, 255, cv::THRESH_BINARY);
    edges.convertTo(edges, CV_8U);
    return edges;
}

//Detect LoG edges by locating significant zero-crossings in the signed response
cv::Mat logDetector(const cv::Mat& image, double sigma, double threshold)
{
    cv::Mat blurred, response, floatImage;
    image.convertTo(floatImage, CV_32F);
    cv::GaussianBlur(floatImage, blurred, cv::Size(0, 0), sigma);
    cv::Laplacian(blurred, response, CV_32F, 3);
    cv::Mat edges = cv::Mat::zeros(image.size(), CV_8U);
    const std::array<cv::Point, 4> directions = { cv::Point(1, 0), cv::Point(0, 1), cv::Point(1, 1), cv::Point(-1, 1) };
    auto crosses = [threshold](float a, float b)
        {
            return ((a < 0 && b > 0) || (a > 0 && b < 0)) && std::abs(a - b) >= threshold;
        };
    for (int y = 1; y < response.rows - 1; ++y)
    {
        for (int x = 1; x < response.cols - 1; ++x)
        {
            float center = response.at<float>(y, x);
            for (const auto& d : directions)
            {
                int nx = x + d.x, ny = y + d.y;
                float next = response.at<float>(ny, nx);
                if (nx > 0 && nx < response.cols - 1 && ny > 0 && ny < response.rows - 1 && crosses(center, next))
                {
                    if (std::abs(center) <= std::abs(next)) edges.at<uchar>(y, x) = 255;
                    else edges.at<uchar>(ny, nx) = 255;
                }
                //Handle a zero lying directly between opposite signs
                if (std::abs(center) < 1e-6f && crosses(response.at<float>(y - d.y, x - d.x), next)) edges.at<uchar>(y, x) = 255;
            }
        }
    }
    return edges;
}

//Detect Canny edges with Gaussian smoothing and L2 gradient magnitude
cv::Mat canny(const cv::Mat& image, double sigma, double low, double high)
{
    cv::Mat blurred, edges;
    cv::GaussianBlur(image, blurred, cv::Size(0, 0), sigma);
    cv::Canny(blurred, edges, low, high, 3, true);
    return edges;
}

//Select an edge detector
cv::Mat detectEdges(const cv::Mat& image, Detector method, const Parameters& p)
{
    switch (method)
    {
    case Detector::Sobel: return sobel(image, p.sobelThreshold);
    case Detector::LoG: return logDetector(image, p.sigma, p.logThreshold);
    case Detector::Canny: return canny(image, p.sigma, p.cannyLow, p.cannyHigh);
    }
    throw std::runtime_error("Invalid detector");
}

//Calculate Shannon entropy of the enhanced image
double calculateEntropy(const cv::Mat& image)
{
    std::array<int, 256> histogram{};
    for (int y = 0; y < image.rows; ++y)
    {
        const uchar* row = image.ptr<uchar>(y);
        for (int x = 0; x < image.cols; ++x) ++histogram[row[x]];
    }
    double entropy = 0;
    for (int count : histogram)
    {
        if (count == 0) continue;
        double p = count / static_cast<double>(image.total());
        entropy -= p * std::log2(p);
    }
    return entropy;
}

//Calculate RMS contrast in 8-bit intensity units
double calculateRMSContrast(const cv::Mat& image)
{
    cv::Scalar mean, deviation;
    cv::meanStdDev(image, mean, deviation);
    return deviation[0];
}

//Build nearby offsets ordered by Euclidean distance
std::vector<cv::Point> matchingOffsets()
{
    std::vector<cv::Point> offsets;
    for (int y = -tolerance; y <= tolerance; ++y)
        for (int x = -tolerance; x <= tolerance; ++x)
            if ((x || y) && x * x + y * y <= tolerance * tolerance) offsets.emplace_back(x, y);
    std::stable_sort(offsets.begin(), offsets.end(), [](const cv::Point& a, const cv::Point& b)
        {
            return a.dot(a) < b.dot(b);
        });
    return offsets;
}

//Match exact pixels first, then greedily match nearest unused ground truth pixels
Metrics evaluateEdges(const cv::Mat& edges, const std::vector<Annotation>& truth)
{
    static const auto offsets = matchingOffsets();
    std::vector<cv::Point> predicted;
    cv::findNonZero(edges, predicted);
    Metrics result;
    result.edgeDensity = predicted.size() / static_cast<double>(edges.total());
    for (const auto& annotation : truth)
    {
        cv::Mat available = annotation.mask.clone();
        std::vector<cv::Point> unmatched;
        int tp = 0;
        for (const auto& point : predicted)
        {
            uchar& value = available.at<uchar>(point.y, point.x);
            if (value)
            {
                value = 0;
                ++tp;
            }
            else unmatched.push_back(point);
        }
        for (const auto& point : unmatched)
        {
            for (const auto& offset : offsets)
            {
                cv::Point q = point + offset;
                if (q.x < 0 || q.y < 0 || q.x >= available.cols || q.y >= available.rows) continue;
                uchar& value = available.at<uchar>(q.y, q.x);
                if (!value) continue;
                value = 0;
                ++tp;
                break;
            }
        }
        double precision = predicted.empty() ? 0.0 : tp / static_cast<double>(predicted.size());
        double recall = annotation.count == 0 ? 0.0 : tp / static_cast<double>(annotation.count);
        result.precision += precision;
        result.recall += recall;
        result.f1 += precision + recall > 0 ? 2 * precision * recall / (precision + recall) : 0.0;
    }
    if (!truth.empty())
    {
        result.precision /= truth.size();
        result.recall /= truth.size();
        result.f1 /= truth.size();
    }
    return result;
}

//Load images and individual human boundary annotations from one dataset split
std::vector<Sample> loadDataset(const fs::path& root, const std::string& split, size_t limit)
{
    std::vector<fs::path> images;
    for (const auto& entry : fs::directory_iterator(root / "images" / split))
        if (entry.is_regular_file() && (entry.path().extension() == ".jpg" || entry.path().extension() == ".png")) images.push_back(entry.path());
    std::sort(images.begin(), images.end());
    std::map<std::string, std::vector<fs::path>> annotations;
    for (const auto& entry : fs::directory_iterator(root / "ground_truth" / split))
    {
        if (!entry.is_regular_file() || entry.path().extension() != ".png") continue;
        std::string name = entry.path().stem().string();
        size_t separator = name.rfind('_');
        if (separator != std::string::npos) annotations[name.substr(0, separator)].push_back(entry.path());
    }
    std::vector<Sample> samples;
    for (const auto& path : images)
    {
        if (limit && samples.size() >= limit) break;
        Sample sample{ path.stem().string(), loadImage(path), {} };
        auto& paths = annotations[sample.id];
        std::sort(paths.begin(), paths.end());
        if (paths.empty()) throw std::runtime_error("Missing annotations for " + sample.id);
        for (const auto& annotationPath : paths)
        {
            cv::Mat mask = loadImage(annotationPath);
            if (mask.size() != sample.image.size()) throw std::runtime_error("Annotation size mismatch: " + annotationPath.string());
            cv::threshold(mask, mask, 0, 255, cv::THRESH_BINARY);
            sample.truth.push_back({ mask, cv::countNonZero(mask) });
        }
        samples.push_back(std::move(sample));
    }
    if (samples.empty()) throw std::runtime_error("No images found in split " + split);
    return samples;
}

//Write an image and create its parent directory if necessary
void saveImage(const fs::path& path, const cv::Mat& image)
{
    fs::create_directories(path.parent_path());
    if (!cv::imwrite(path.string(), image)) throw std::runtime_error("Cannot write: " + path.string());
}

//Create a labeled grayscale tile for the comparison grid
cv::Mat labeledTile(const cv::Mat& image, const std::string& label)
{
    cv::Mat tile;
    cv::copyMakeBorder(image, tile, 28, 0, 0, 0, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::putText(tile, label, cv::Point(5, 19), cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(255), 1, cv::LINE_AA);
    return tile;
}

//Run all 12 combinations for one condition, optionally exporting images and metrics
void runCondition(const Sample& sample, int c, const Parameters& p, const fs::path& out, bool saveImages, std::ofstream* csv, std::map<std::tuple<int, int, int>, Average>& averages)
{
    cv::Mat degraded = degradeImage(sample.image, conditions[c], imageSeed(sample.id, c));
    fs::path folder = out / "images" / sample.id / conditions[c].name;
    std::vector<cv::Mat> gridRows;
    if (saveImages)
    {
        saveImage(folder / "original.png", sample.image);
        saveImage(folder / "degraded.png", degraded);
        for (size_t i = 0; i < sample.truth.size(); ++i) saveImage(folder / ("truth_" + std::to_string(i) + ".png"), sample.truth[i].mask);
    }
    for (int e = 0; e < 4; ++e)
    {
        cv::Mat enhanced = enhanceImage(degraded, static_cast<Enhancement>(e), p);
        double entropy = calculateEntropy(enhanced), contrast = calculateRMSContrast(enhanced);
        std::vector<cv::Mat> tiles;
        if (saveImages)
        {
            saveImage(folder / (enhancementNames[e] + ".png"), enhanced);
            tiles.push_back(labeledTile(enhanced, enhancementNames[e]));
        }
        for (int d = 0; d < 3; ++d)
        {
            cv::Mat edges = detectEdges(enhanced, static_cast<Detector>(d), p);
            Metrics m = evaluateEdges(edges, sample.truth);
            m.entropy = entropy;
            m.rmsContrast = contrast;
            if (csv)
            {
                *csv << sample.id << ',' << conditions[c].name << ',' << enhancementNames[e] << ',' << detectorNames[d] << ',' << m.precision << ',' << m.recall << ',' << m.f1 << ',' << m.edgeDensity << ',' << m.entropy << ',' << m.rmsContrast << ',' << cv::countNonZero(edges) << '\n';
                Average& a = averages[{c, e, d}];
                a.sum.precision += m.precision;
                a.sum.recall += m.recall;
                a.sum.f1 += m.f1;
                a.sum.edgeDensity += m.edgeDensity;
                a.sum.entropy += m.entropy;
                a.sum.rmsContrast += m.rmsContrast;
                ++a.count;
            }
            if (saveImages)
            {
                saveImage(folder / (enhancementNames[e] + "_" + detectorNames[d] + ".png"), edges);
                tiles.push_back(labeledTile(edges, detectorNames[d]));
            }
        }
        if (saveImages)
        {
            cv::Mat row;
            cv::hconcat(tiles, row);
            gridRows.push_back(row);
        }
    }
    if (saveImages)
    {
        cv::Mat grid;
        cv::vconcat(gridRows, grid);
        saveImage(folder / "comparison.png", grid);
    }
}

//Score a setting on validation images only, using the three degraded conditions
double validationScore(const std::vector<Sample>& samples, const Parameters& p, Enhancement enhancement, int detector)
{
    double sum = 0;
    int count = 0;
    for (const auto& sample : samples)
    {
        for (int c = 1; c < static_cast<int>(conditions.size()); ++c)
        {
            cv::Mat degraded = degradeImage(sample.image, conditions[c], imageSeed(sample.id, c));
            cv::Mat enhanced = enhanceImage(degraded, enhancement, p);
            for (int d = 0; d < 3; ++d)
            {
                if (detector >= 0 && d != detector) continue;
                sum += evaluateEdges(detectEdges(enhanced, static_cast<Detector>(d), p), sample.truth).f1;
                ++count;
            }
        }
    }
    return sum / count;
}

//Tune baseline detector thresholds, then enhancement settings; freeze all settings for testing
Parameters tuneParameters(const std::vector<Sample>& validation, const fs::path& out)
{
    Parameters p;
    std::ofstream log(out / "tuning.csv");
    if (!log) throw std::runtime_error("Cannot open tuning.csv");
    log << "method,parameter1,parameter2,mean_f1\n" << std::fixed << std::setprecision(6);
    for (int d = 0; d < 3; ++d)
    {
        double best = -1;
        Parameters chosen = p;
        const std::array<double, 3> values = d == 0 ? std::array<double, 3>{50, 100, 150} : d == 1 ? std::array<double, 3>{8, 15, 30} : std::array<double, 3>{ 25, 50, 75 };
        for (double v : values)
        {
            Parameters candidate = p;
            if (d == 0) candidate.sobelThreshold = v;
            else if (d == 1) candidate.logThreshold = v;
            else
            {
                candidate.cannyLow = v;
                candidate.cannyHigh = 3 * v;
            }
            double score = validationScore(validation, candidate, Enhancement::None, d);
            log << detectorNames[d] << ',' << v << ',' << (d == 2 ? 3 * v : 0) << ',' << score << '\n';
            if (score > best)
            {
                best = score;
                chosen = candidate;
            }
        }
        p = chosen;
        std::cout << "Tuned " << detectorNames[d] << ": F1=" << best << '\n';
    }
    double best = -1;
    Parameters chosen = p;
    for (double clip : {1.0, 2.0, 4.0})
    {
        for (int grid : {4, 8})
        {
            Parameters candidate = p;
            candidate.clipLimit = clip;
            candidate.tileGrid = grid;
            double score = validationScore(validation, candidate, Enhancement::CLAHE, -1);
            log << "clahe," << clip << ',' << grid << ',' << score << '\n';
            if (score > best)
            {
                best = score;
                chosen = candidate;
            }
        }
    }
    p = chosen;
    std::cout << "Tuned CLAHE: F1=" << best << '\n';
    best = -1;
    for (double gamma : {0.5, 0.8, 1.2})
    {
        Parameters candidate = p;
        candidate.gamma = gamma;
        double score = validationScore(validation, candidate, Enhancement::Gamma, -1);
        log << "gamma," << gamma << ",0," << score << '\n';
        if (score > best)
        {
            best = score;
            p.gamma = gamma;
        }
    }
    std::cout << "Tuned gamma: F1=" << best << '\n';
    return p;
}

//Save the selected parameters for reproducibility
void saveParameters(const Parameters& p, const fs::path& out, size_t validationCount, size_t testCount)
{
    std::ofstream file(out / "parameters.csv");
    if (!file) throw std::runtime_error("Cannot open parameters.csv");
    file << "parameter,value\nvalidation_images," << validationCount << "\ntest_images," << testCount << "\nclip_limit," << p.clipLimit << "\ntile_grid," << p.tileGrid << "\ngamma," << p.gamma << "\nsobel_threshold," << p.sobelThreshold << "\nlog_threshold," << p.logThreshold << "\ncanny_low," << p.cannyLow << "\ncanny_high," << p.cannyHigh << "\nsigma," << p.sigma << "\nmatching_tolerance," << tolerance << '\n';
}

//Export macro-averaged metrics for each condition, enhancement and detector
void saveSummary(const std::map<std::tuple<int, int, int>, Average>& averages, const fs::path& out)
{
    std::ofstream file(out / "summary.csv");
    if (!file) throw std::runtime_error("Cannot open summary.csv");
    file << "condition,enhancement,detector,images,precision,recall,f1,edge_density,entropy,rms_contrast\n" << std::fixed << std::setprecision(6);
    for (const auto& entry : averages)
    {
        auto [c, e, d] = entry.first;
        const Average& a = entry.second;
        const Metrics& m = a.sum;
        double n = a.count;
        file << conditions[c].name << ',' << enhancementNames[e] << ',' << detectorNames[d] << ',' << a.count << ',' << m.precision / n << ',' << m.recall / n << ',' << m.f1 / n << ',' << m.edgeDensity / n << ',' << m.entropy / n << ',' << m.rmsContrast / n << '\n';
    }
}

//Run a single image or tune on validation data and evaluate on the test split
int main(int argc, char** argv)
{
    try
    {
        if (argc < 3)
        {
            std::cout << "Usage:\n  edge_project --image photo.jpg [output]\n  edge_project --dataset data [output] [validation_limit=20] [test_limit=0]\n0 means all images.\n";
            return 1;
        }
        std::string mode = argv[1];
        fs::path input = argv[2], out = argc >= 4 ? argv[3] : "results";
        fs::create_directories(out);
        Parameters p;
        std::map<std::tuple<int, int, int>, Average> averages;
        if (mode == "--image")
        {
            Sample sample{ input.stem().string(), loadImage(input), {} };
            for (int c = 0; c < 4; ++c) runCondition(sample, c, p, out, true, nullptr, averages);
            saveParameters(p, out, 0, 0);
            std::cout << "Saved 48 edge maps and 4 comparison grids. No ground truth or accuracy scores used.\n";
        }
        else if (mode == "--dataset")
        {
            size_t validationLimit = argc >= 5 ? std::stoull(argv[4]) : 20;
            size_t testLimit = argc >= 6 ? std::stoull(argv[5]) : 0;
            auto validation = loadDataset(input, "val", validationLimit);
            auto test = loadDataset(input, "test", testLimit);
            std::cout << "Validation images: " << validation.size() << ", test images: " << test.size() << '\n';
            p = tuneParameters(validation, out);
            saveParameters(p, out, validation.size(), test.size());
            std::ofstream csv(out / "metrics.csv");
            if (!csv) throw std::runtime_error("Cannot open metrics.csv");
            csv << "image,condition,enhancement,detector,precision,recall,f1,edge_density,entropy,rms_contrast,edge_pixels\n" << std::fixed << std::setprecision(6);
            for (size_t i = 0; i < test.size(); ++i)
            {
                for (int c = 0; c < 4; ++c) runCondition(test[i], c, p, out, i < 3, &csv, averages);
                std::cout << "Test image " << i + 1 << '/' << test.size() << ": " << test[i].id << '\n';
            }
            saveSummary(averages, out);
            std::cout << "Finished: " << test.size() * 48 << " test combinations.\n";
        }
        else throw std::runtime_error("Unknown mode: " + mode);
        std::cout << "Output: " << fs::absolute(out).string() << '\n';
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}

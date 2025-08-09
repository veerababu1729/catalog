// solve.cpp
// Compile: g++ -std=c++17 -O2 solve.cpp -o solve
#include <bits/stdc++.h>
#include <boost/multiprecision/cpp_int.hpp>
using namespace std;
using boost::multiprecision::cpp_int;

// Simple rational type using big integers (exact arithmetic)
struct BigR {
    cpp_int num;
    cpp_int den; // always positive
    BigR(): num(0), den(1) {}
    BigR(cpp_int n): num(n), den(1) {}
    BigR(cpp_int n, cpp_int d) {
        if (d == 0) throw runtime_error("zero denom");
        if (d < 0) { n = -n; d = -d; }
        cpp_int g = gcd(abs(n), d);
        num = n / g; den = d / g;
    }
    static cpp_int abs(cpp_int a){ return a < 0 ? -a : a; }
    static cpp_int gcd(cpp_int a, cpp_int b) {
        if (a < 0) a = -a;
        if (b < 0) b = -b;
        while (b != 0) {
            cpp_int r = a % b;
            a = b; b = r;
        }
        return a;
    }
};
BigR operator+(const BigR &a, const BigR &b) {
    cpp_int n = a.num * b.den + b.num * a.den;
    cpp_int d = a.den * b.den;
    return BigR(n, d);
}
BigR operator-(const BigR &a, const BigR &b) {
    cpp_int n = a.num * b.den - b.num * a.den;
    cpp_int d = a.den * b.den;
    return BigR(n, d);
}
BigR operator*(const BigR &a, const BigR &b) {
    return BigR(a.num * b.num, a.den * b.den);
}
BigR operator/(const BigR &a, const BigR &b) {
    if (b.num == 0) throw runtime_error("divide by zero rational");
    cpp_int n = a.num * b.den;
    cpp_int d = a.den * b.num;
    if (d < 0) { n = -n; d = -d; }
    return BigR(n, d);
}

string bigIntToString(const cpp_int &x) {
    std::ostringstream ss;
    ss << x;
    return ss.str();
}
string bigRToString(const BigR &r) {
    if (r.den == 1) return bigIntToString(r.num);
    return bigIntToString(r.num) + "/" + bigIntToString(r.den);
}

// Parse JSON-like file minimally to extract keys n,k and points
string slurpFile(const string &path) {
    ifstream in(path);
    if (!in) throw runtime_error("cannot open input file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

int toDigit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'z') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'Z') return 10 + (c - 'A');
    return -1;
}

// convert string value in base b to big integer
cpp_int convertBaseToBigInt(const string &s, int base) {
    cpp_int acc = 0;
    for (char ch : s) {
        if (isspace((unsigned char)ch)) continue;
        int d = toDigit(ch);
        if (d < 0 || d >= base) {
            throw runtime_error("digit out of range for base: char=" + string(1,ch));
        }
        acc *= base;
        acc += d;
    }
    return acc;
}

// Minimal JSON-ish extractor using regex to find "keys" "n","k" and numbered entries
pair<pair<int,int>, vector<tuple<int,int,string>>> parseInput(const string &content) {
    // find n and k
    regex keys_re(R"("keys"\s*:\s*\{\s*"n"\s*:\s*(\d+)\s*,\s*"k"\s*:\s*(\d+)\s*\})");
    smatch m;
    int n=0,k=0;
    if (regex_search(content, m, keys_re)) {
        n = stoi(m[1].str());
        k = stoi(m[2].str());
    } else {
        throw runtime_error("couldn't parse keys n,k");
    }

    // find each numbered node: "1": { "base": "6", "value": "..." }
    // We'll use a regex that finds "digitKey": { ... "base": "X" ... "value": "Y" ... }
    regex entry_re(R"("(\d+)"\s*:\s*\{\s*([^}]*?)\})", std::regex::ECMAScript);
    auto begin = sregex_iterator(content.begin(), content.end(), entry_re);
    auto end = sregex_iterator();
    vector<tuple<int,int,string>> entries;
    for (auto it = begin; it != end; ++it) {
        smatch mm = *it;
        string keystr = mm[1].str();
        string inside = mm[2].str();
        // extract base and value
        regex base_re(R"("base"\s*:\s*"(.*?)")");
        regex val_re(R"("value"\s*:\s*"(.*?)")");
        smatch mb, mv;
        if (regex_search(inside, mb, base_re) && regex_search(inside, mv, val_re)) {
            int base = stoi(mb[1].str());
            string value = mv[1].str();
            int key = stoi(keystr);
            entries.emplace_back(key, base, value);
        }
    }
    // Return n,k and entries
    return {{n,k}, entries};
}

// Solve Vandermonde linear system with rationals via Gaussian elimination
// Points: (x_i, y_i), i=0..k-1
vector<BigR> solvePolynomialCoeffs(const vector<cpp_int> &xs, const vector<cpp_int> &ys) {
    int k = (int)xs.size();
    // Build augmented matrix: k rows, k+1 cols
    vector<vector<BigR>> A(k, vector<BigR>(k+1));
    for (int i = 0; i < k; ++i) {
        cpp_int xp = 1;
        for (int j = 0; j < k; ++j) {
            A[i][j] = BigR(xp);
            xp *= xs[i];
        }
        A[i][k] = BigR(ys[i]);
    }
    // Gaussian elimination
    for (int col = 0, row = 0; col < k && row < k; ++col, ++row) {
        // find pivot with non-zero in column col from row..k-1
        int sel = -1;
        for (int i = row; i < k; ++i) {
            if (A[i][col].num != 0) { sel = i; break; }
        }
        if (sel == -1) {
            // matrix singular (shouldn't happen if distinct x and enough points)
            throw runtime_error("singular matrix while solving polynomial");
        }
        swap(A[sel], A[row]);
        // Normalize pivot row to make pivot 1
        BigR piv = A[row][col];
        for (int j = col; j <= k; ++j) A[row][j] = A[row][j] / piv;
        // eliminate other rows
        for (int i = 0; i < k; ++i) {
            if (i == row) continue;
            BigR factor = A[i][col];
            if (factor.num == 0) continue;
            for (int j = col; j <= k; ++j) {
                A[i][j] = A[i][j] - factor * A[row][j];
            }
        }
    }
    // Extract solution
    vector<BigR> sol(k);
    for (int i = 0; i < k; ++i) sol[i] = A[i][k];
    return sol;
}

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            cerr << "Usage: " << argv[0] << " input.json\n";
            return 1;
        }
        string content = slurpFile(argv[1]);
        auto parsed = parseInput(content);
        int n = parsed.first.first;
        int k = parsed.first.second;
        auto entries = parsed.second;

        // Sort entries by the key integer (the JSON object's numeric key)
        sort(entries.begin(), entries.end(), [](auto &a, auto &b){
            return get<0>(a) < get<0>(b);
        });

        // We'll pick the first k entries (after sorting by key) to solve
        if ((int)entries.size() < k) {
            throw runtime_error("not enough entries found to reach k");
        }

        vector<cpp_int> xs;
        vector<cpp_int> ys;
        cout << "Using points (x,y) decoded:\n";
        for (int i = 0; i < k; ++i) {
            int x = get<0>(entries[i]);
            int base = get<1>(entries[i]);
            string val = get<2>(entries[i]);
            cpp_int y = convertBaseToBigInt(val, base);
            xs.push_back(cpp_int(x));
            ys.push_back(y);
            cout << "  x=" << x << "  base=" << base << "  value_str=" << val << "  => y=" << y << "\n";
        }
        cout << "Polynomial degree m = k-1 = " << (k-1) << "\n";

        // Solve for coefficients
        vector<BigR> coeffs = solvePolynomialCoeffs(xs, ys);
        // We assume secret c = constant term = coeffs[0]
        cout << "Found coefficients (a0 ... a" << (k-1) << "):\n";
        for (size_t i = 0; i < coeffs.size(); ++i) {
            cout << "  a" << i << " = " << bigRToString(coeffs[i]) << "\n";
        }
        cout << "\nSecret c (assumed = constant term a0) = " << bigRToString(coeffs[0]) << "\n";
    } catch (const std::exception &ex) {
        cerr << "Error: " << ex.what() << "\n";
        return 2;
    }
    return 0;
}

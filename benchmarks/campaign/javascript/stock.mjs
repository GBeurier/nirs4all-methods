// The same bundle runs in Node for the CLI and in the SDK's Chromium page.
import { Matrix, QR, SVD } from 'ml-matrix';
import { kmeans } from 'ml-kmeans';
import { PCA } from 'ml-pca';
import { KOPLS, OPLS, PLS, oplsNipals } from 'ml-pls';
import smooth from 'ml-savitzky-golay';
import { sgg } from 'ml-savitzky-golay-generalized';
import { xNormed } from 'ml-spectra-processing';

export function compare({method, pkg, x, y, params, centers}) {
  const X = new Matrix(x);
  switch (method) {
    case 'ridge': {
      const z = X.center('column');
      const design = new Matrix([...z.to2DArray(), ...Matrix.eye(X.columns).to2DArray()]);
      const target = new Matrix(y);
      const mean = target.mean();
      const rhs = new Matrix([...target.sub(mean).to2DArray(), ...Matrix.zeros(X.columns, 1).to2DArray()]);
      return z.mmul(new QR(design).solve(rhs)).add(mean).to2DArray();
    }
    case 'baseline':
      return X.center('column').to2DArray();
    case 'standard_scale':
      return X.center('column').scale('column').to2DArray();
    case 'simple_scale':
      return X.scaleColumns().to2DArray();
    case 'normalize':
      return X.divRowVector(x[0].map((_, i) => X.getColumnVector(i).norm())).to2DArray();
    case 'log_transform':
      return X.log().to2DArray();
    case 'flexible_pca':
      return new PCA(X).predict(X, {nComponents: 2}).to2DArray();
    case 'flexible_svd': {
      const v = new SVD(X, {autoTranspose: true}).rightSingularVectors;
      return X.mmul(v.subMatrixColumn([0, 1])).to2DArray();
    }
    case 'detrend': {
      const design = new Matrix(x[0].map((_, i) => [1, i / (X.columns - 1)]));
      const fit = design.mmul(new QR(design).solve(X.transpose()));
      return X.sub(fit.transpose()).to2DArray();
    }
    case 'savitzky_golay': {
      const opts = {windowSize: 7, polynomial: 2, derivative: 0};
      if (pkg === 'ml-savitzky-golay-generalized') {
        return x.map(row => Array.from(sgg(row, 1, opts)));
      }
      return x.map(row => smooth(row, 1, {...opts, pad: 'pre', padValue: 'replicate'}));
    }
    case 'snv':
      return X.center('row').scale('row').to2DArray();
    case 'row_l2_normalize':
      return x.map(row => Matrix.rowVector(row).div(Matrix.rowVector(row).norm()).to1DArray());
    case 'area_normalization':
      return x.map(row => Array.from(xNormed(row, {algorithm: 'sum'})));
    case 'kmeans': {
      const fit = kmeans(x, centers.length, {initialization: centers, tolerance: 0, maxIterations: 100});
      const train = fit.centroids.map(c => {
        const d2 = x.map(row => row.reduce((sum, v, j) => sum + (v - c[j]) ** 2, 0));
        return d2.indexOf(Math.min(...d2));
      });
      return x.map((_, i) => Number(!train.includes(i)));
    }
    case 'opls_da': {
      const ids = x.map((_, i) => i);
      const cvFolds = Array.from({length: 7}, (_, k) => ({
        trainIndex: ids.filter(i => i % 7 !== k),
        testIndex: ids.filter(i => i % 7 === k),
      }));
      const model = new OPLS(x, y, {maxComponents: 1, cvFolds});
      return model.predict(X).yHat.to1DArray().map(score => Number(score > 0));
    }
    case 'osc': {
      const mean = X.mean('column');
      const fit = oplsNipals(X.center('column'), new Matrix(y).center('column'));
      return fit.filteredX.addRowVector(mean).to2DArray();
    }
    case 'pls_regression': {
      const m = new PLS({latentVectors: 2, tolerance: 1e-12, scale: true});
      m.train(X.clone(), new Matrix(y));
      return m.predict(X).to2DArray();
    }
    case 'kopls': {
      // All evaluation rows are calibration rows. Center both axes of the Gram matrix.
      const k = new Matrix(x.map(a => x.map(b =>
        Math.exp(-params.gamma * a.reduce((s, v, j) => s + (v - b[j]) ** 2, 0)))));
      k.center('column').center('row');
      const Y = new Matrix(y);
      const mean = Y.mean('column');
      const m = new KOPLS({
        kernel: {compute: () => k.clone()}, predictiveComponents: 1, orthogonalComponents: 1,
      });
      m.train(X, Y.center('column'));
      return m.predict(X).prediction.addRowVector(mean).to2DArray();
    }
    default:
      throw new Error('No matching stock implementation for ' + method);
  }
}

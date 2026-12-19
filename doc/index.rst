TSRadar
=======

TSRadar is a `benchopt <https://benchopt.github.io>`_ benchmark of time series
foundation models on four tasks: forecasting, classification, anomaly
detection and event detection. It backs a community position paper on the
evaluation of these models, so a fair comparison across models matters more
than the best score of any one of them.

.. raw:: html

   <style>
   div.benchopt-add svg { display: block; width: 100%; height: auto;
                          max-width: 1200px; margin: 0.5rem auto 1.5rem; }
   #bo-add-v { display: none; }
   @media (max-width: 600px) {
     div.benchopt-add #bo-add { display: none; }
     div.benchopt-add #bo-add-v { display: block; max-width: 560px; }
   }
   </style>
   <div class="benchopt-add" aria-label="Add your method or your data to the benchmark: benchopt runs every method with the same data and metric, and shows how they compare.">

.. raw:: html
   :file: _static/benchopt_add_method.svg

.. raw:: html
   :file: _static/benchopt_add_method_v.svg

.. raw:: html

   </div>
   <script>
   // Show the time series example, and follow the theme switch of the page.
   (() => {
     const html = document.documentElement;
     const svgs = document.querySelectorAll("#bo-add, #bo-add-v");
     svgs.forEach((svg) => svg.setAttribute("data-example", "ts"));
     const sync = () => svgs.forEach((svg) => svg.setAttribute("data-theme", html.dataset.theme || "light"));
     sync();
     new MutationObserver(sync).observe(html, {attributes: true, attributeFilter: ["data-theme"]});
   })();
   </script>

.. toctree::
   :hidden:

   adding_a_model
   adding_a_dataset
   tabular_fm
   reference

.. rubric:: Contributing

- :doc:`adding_a_model`
- :doc:`adding_a_dataset`
- :doc:`tabular_fm`

.. rubric:: Reference

- :doc:`interface`
- :doc:`datasets`
- :doc:`solvers`
- :doc:`metrics`
- :doc:`api`
